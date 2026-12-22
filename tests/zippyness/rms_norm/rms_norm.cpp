// Single-pass RMSNorm over the rows of a row-major f32 matrix, written with Ubu.
//
// One block per row. Each thread owns cols_per_thread contiguous columns of its
// row, loads them once into registers, sums their squares there, joins one
// cooperative block reduction, then scales the same registers and stores them.
#include "measure_bandwidth_of_invocation.hpp"
#include "validate.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <string_view>
#include <system_error>
#include <vector>
#include <ubu/ubu.hpp>

namespace
{

inline constexpr ubu::constant<7168> num_cols;
inline constexpr ubu::constant<8> cols_per_thread;
inline constexpr ubu::constant<7168/8> block_size;

// How wide a global access is is not something a Ubu view can state, and this
// circle has no alignment intrinsic to say it either, so the width rides on the
// element type instead: the views below are views of 16-byte quads of floats,
// and flatten/unflatten turn a thread's quads into the floats it computes on.
// Those two are register shuffles and are the only place the kernel body leaves
// Ubu's vocabulary.
inline constexpr ubu::constant<4> quad_size;
inline constexpr auto quads_per_thread = cols_per_thread / quad_size;

struct alignas(4 * sizeof(float)) quad
{
  float v[4];
};

using thread_registers = ubu::inplace_vector<float, cols_per_thread>;
using thread_quads = ubu::inplace_vector<quad, quads_per_thread>;


// inplace_vector has no push_back, so both of these size the result up front
// and assign through operator[].
constexpr thread_registers flatten(const thread_quads& quads)
{
  thread_registers result(cols_per_thread, 0.f);

  #pragma unroll
  for(int i = 0; i < quads_per_thread; ++i)
  {
    #pragma unroll
    for(int j = 0; j < quad_size; ++j) result[quad_size * i + j] = quads[i].v[j];
  }

  return result;
}


constexpr thread_quads unflatten(const thread_registers& floats)
{
  thread_quads result(quads_per_thread, quad{});

  #pragma unroll
  for(int i = 0; i < quads_per_thread; ++i)
  {
    #pragma unroll
    for(int j = 0; j < quad_size; ++j) result[i].v[j] = floats[quad_size * i + j];
  }

  return result;
}


template<class T>
constexpr auto as_quads(std::span<T> floats)
{
  using quad_type = std::conditional_t<std::is_const_v<T>, const quad, quad>;

  return std::span<quad_type>(reinterpret_cast<quad_type*>(floats.data()), floats.size() / 4);
}


// A matrix of thread slices: element (thread, row) is the 1-D view of the
// quads that make up the cols_per_thread contiguous columns that thread owns
// within that row.
template<class T>
constexpr ubu::matrix auto thread_slices(std::span<T> data, int num_rows)
{
  using namespace ubu;

  // quad q of row r lives at r*(num_cols/quad_size) + q
  strided_layout layout(std::tuple(quads_per_thread, block_size, num_rows),
                        std::tuple(1_c,              quads_per_thread, num_cols / quad_size));

  return nestle(compose(as_quads(data), layout));
}


// A vector of thread slices of the weight: element (thread) is the 1-D view of
// the quads that make up the cols_per_thread contiguous weights that thread
// applies.
template<class T>
constexpr ubu::vector_like auto weight_slices(std::span<T> weight)
{
  using namespace ubu;

  return nestle(compose(as_quads(weight), column_major_layout(std::pair(quads_per_thread, block_size))));
}


// The block reduction stages one std::optional<float> per warp through a
// buffer; the broadcast that follows it allocates one float after that
// buffer is given back.
constexpr std::size_t local_workspace_size()
{
  return ubu::dynamic_size_in_bytes_of_coop_alloca(sizeof(std::optional<float>) * (block_size / ubu::cuda::warp_size));
}


struct square
{
  constexpr float operator()(float x) const { return x * x; }
};


ubu::cuda::event rms_norm(ubu::cuda::device_executor gpu,
                          ubu::cuda::device_allocator<std::byte> alloc,
                          const ubu::cuda::event& before,
                          std::span<const float> input,
                          std::span<const float> weight,
                          std::span<float> output,
                          int num_rows,
                          float epsilon)
{
  using namespace ubu;

  matrix auto in  = thread_slices(input, num_rows);
  matrix auto out = thread_slices(output, num_rows);
  vector_like auto w = weight_slices(weight);

  auto shape = in.shape();
  std::pair workspace_shape(local_workspace_size(), 0_c);

  return bulk_execute_with_workspace_after(gpu, alloc, before, shape, workspace_shape,
                                           [=](ubu::int2 idx, ubu::workspace auto ws)
  {
    basic_cooperator grid(idx, shape, ws);
    auto block = subgroup(grid);

    // the one read of the input: this thread's columns, into registers
    thread_registers x = flatten(load(in[idx]));

    // sum of squares within those registers
    std::optional thread_sum = reduce(transform(x, square{}), std::plus{});

    // the one cooperative reduction, then every thread takes the row's total
    std::optional row_sum = coop_reduce(block, thread_sum, std::plus{});
    float sum_of_squares = *broadcast(block, 0, row_sum);

    float scale = rsqrtf(sum_of_squares / float(num_cols) + epsilon);

    // scale the same registers and write them out
    thread_registers my_weight = flatten(load(w[id(block)]));
    auto scale_by_weight = [scale](float v, float wt) { return v * scale * wt; };
    unflatten(load(transform(x, my_weight, scale_by_weight))).store(out[idx]);
  });
}


// h = x + residual; residual <- h; x <- rmsnorm(h) * weight
ubu::cuda::event fused_add_rms_norm(ubu::cuda::device_executor gpu,
                                    ubu::cuda::device_allocator<std::byte> alloc,
                                    const ubu::cuda::event& before,
                                    std::span<float> input,
                                    std::span<float> residual,
                                    std::span<const float> weight,
                                    int num_rows,
                                    float epsilon)
{
  using namespace ubu;

  matrix auto in  = thread_slices(input, num_rows);
  matrix auto res = thread_slices(residual, num_rows);
  vector_like auto w = weight_slices(weight);

  auto shape = in.shape();
  std::pair workspace_shape(local_workspace_size(), 0_c);

  return bulk_execute_with_workspace_after(gpu, alloc, before, shape, workspace_shape,
                                           [=](ubu::int2 idx, ubu::workspace auto ws)
  {
    basic_cooperator grid(idx, shape, ws);
    auto block = subgroup(grid);

    // the one read of each input: this thread's columns, into registers
    thread_registers x = flatten(load(in[idx]));
    thread_registers r = flatten(load(res[idx]));
    thread_registers h = load(transform(x, r, std::plus{}));

    // the sum becomes the new residual
    unflatten(h).store(res[idx]);

    std::optional thread_sum = reduce(transform(h, square{}), std::plus{});

    std::optional row_sum = coop_reduce(block, thread_sum, std::plus{});
    float sum_of_squares = *broadcast(block, 0, row_sum);

    float scale = rsqrtf(sum_of_squares / float(num_cols) + epsilon);

    thread_registers my_weight = flatten(load(w[id(block)]));
    auto scale_by_weight = [scale](float v, float wt) { return v * scale * wt; };
    unflatten(load(transform(h, my_weight, scale_by_weight))).store(in[idx]);
  });
}


// ---------------------------------------------------------------- harness

#define CHECK(e) do { cudaError_t err = (e); if(err != cudaSuccess) { \
  std::printf("cuda error \"%s\" at line %d\n", cudaGetErrorString(err), __LINE__); std::exit(1); } } while(0)


float* device_alloc(std::size_t num_floats)
{
  float* result = nullptr;
  CHECK(cudaMalloc(&result, num_floats * sizeof(float)));
  return result;
}


void to_device(float* dst, const std::vector<float>& src)
{
  CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
}


std::vector<float> rows_to_host(const float* src, int num_rows)
{
  std::vector<float> result(std::size_t(num_rows) * num_cols);
  CHECK(cudaMemcpy(result.data(), src, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
  return result;
}


// the way validate.hpp does it: compute a reference, compare, throw on mismatch
void validate_rows(const std::vector<float>& expected,
                   const std::vector<float>& result,
                   int num_rows,
                   const char* test_name,
                   float tolerance = 1e-5f)
{
  int num_mismatches = 0;

  for(std::size_t i = 0; i < std::size_t(num_rows) * num_cols; ++i)
  {
    float e = expected[i];
    float r = result[i];
    float relative_error = std::abs(e - r) / std::max(std::abs(e), 1e-30f);

    if(relative_error > tolerance)
    {
      if(num_mismatches < 5)
      {
        std::printf("%s failed at element %zu: expected %g, got %g (relative error %g)\n",
                    test_name, i, e, r, relative_error);
      }
      ++num_mismatches;
    }
  }

  if(num_mismatches)
  {
    std::printf("%s failed: %d mismatches\n", test_name, num_mismatches);
    std::exit(1);
  }

  std::printf("%-20s validated %d rows against a cpu reference\n", test_name, num_rows);
}


void reference_rms_norm(const std::vector<float>& x, const std::vector<float>& w,
                        std::vector<float>& out, int num_rows, float epsilon)
{
  for(int r = 0; r < num_rows; ++r)
  {
    double ss = 0;
    for(int j = 0; j < num_cols; ++j)
    {
      double v = x[std::size_t(r) * num_cols + j];
      ss += v * v;
    }

    double scale = 1.0 / std::sqrt(ss / double(num_cols) + double(epsilon));

    for(int j = 0; j < num_cols; ++j)
    {
      out[std::size_t(r) * num_cols + j] = float(x[std::size_t(r) * num_cols + j] * scale * w[j]);
    }
  }
}


// warm-up launches, then a median over many launches, cudaEvent timed
template<class F>
double median_milliseconds_per_launch(int num_warmup, int num_repetitions, int launches_per_repetition, F launch)
{
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));

  for(int i = 0; i < num_warmup; ++i) launch(i);
  CHECK(cudaDeviceSynchronize());

  std::vector<double> samples;

  for(int rep = 0; rep < num_repetitions; ++rep)
  {
    CHECK(cudaEventRecord(start));
    for(int i = 0; i < launches_per_repetition; ++i) launch(i);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    samples.push_back(double(milliseconds) / launches_per_repetition);
  }

  std::sort(samples.begin(), samples.end());

  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));

  return samples[samples.size() / 2];
}


void report(const char* name, double milliseconds, double bytes)
{
  double gigabytes_per_second = bytes / 1e9 / (milliseconds / 1e3);

  std::printf("%-20s %.4f ms/launch   %.1f GB/s over %.1f MB analytic traffic   %.0f%% of theoretical peak\n",
              name, milliseconds, gigabytes_per_second, bytes / 1048576.0,
              100.0 * gigabytes_per_second / theoretical_peak_bandwidth_in_gigabytes_per_second());
}

} // end anonymous namespace


int main(int argc, char** argv)
{
  using namespace ubu;

  int num_rows = 4096;
  int num_launches = 100;
  int num_repetitions = 11;

  if(argc == 2 and std::string_view(argv[1]) == "quick")
  {
    num_launches = 30;
    num_repetitions = 3;
  }
  else
  {
    // up to three positive numbers: rows, launches, repetitions
    int* parameters[] = {&num_rows, &num_launches, &num_repetitions};

    for(int i = 1; i < argc; ++i)
    {
      std::string_view arg(argv[i]);
      int value = 0;
      auto [end, error] = std::from_chars(arg.data(), arg.data() + arg.size(), value);

      if(i > 3 or error != std::errc() or end != arg.data() + arg.size() or value <= 0)
      {
        std::cerr << "Unrecognized argument \"" << arg << "\"" << std::endl;
        return -1;
      }

      *parameters[i - 1] = value;
    }
  }
  constexpr int num_buffer_sets = 4;

  float epsilon = 1e-6f;
  std::size_t num_elements = std::size_t(num_rows) * num_cols;
  std::size_t num_bytes = num_elements * sizeof(float);

  // validate.hpp's device_name returns a string_view into a cudaDeviceProp that
  // has already gone out of scope, so ask for the name here instead
  cudaDeviceProp properties;
  CHECK(cudaGetDeviceProperties(&properties, 0));

  std::printf("%s: rows=%d cols=%d cols_per_thread=%d block_size=%d grid=%d  %.1f MB per array\n",
              properties.name, num_rows, int(num_cols), int(cols_per_thread), int(block_size), num_rows,
              num_bytes / 1048576.0);

  // host data
  std::mt19937 rng(13);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);

  std::vector<float> h_x(num_elements), h_residual(num_elements), h_w(num_cols);
  for(auto& v : h_x) v = dist(rng);
  for(auto& v : h_residual) v = dist(rng);
  for(auto& v : h_w) v = dist(rng);

  // device data: rotating sets, allocated once, launched many times
  std::vector<float*> d_in(num_buffer_sets), d_out(num_buffer_sets), d_residual(num_buffer_sets);
  for(int s = 0; s < num_buffer_sets; ++s)
  {
    d_in[s] = device_alloc(num_elements);
    d_out[s] = device_alloc(num_elements);
    d_residual[s] = device_alloc(num_elements);
    to_device(d_in[s], h_x);
    to_device(d_residual[s], h_residual);
    CHECK(cudaMemset(d_out[s], 0, num_bytes));
  }
  float* d_w = device_alloc(num_cols);
  to_device(d_w, h_w);

  cuda::device_executor gpu;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(gpu);

  std::span<const float> weight(d_w, std::size_t(num_cols));

  auto launch_rms_norm = [&](int i)
  {
    int s = i % num_buffer_sets;
    rms_norm(gpu, alloc, before,
             std::span<const float>(d_in[s], num_elements), weight,
             std::span<float>(d_out[s], num_elements), num_rows, epsilon);
  };

  auto launch_fused = [&](int i)
  {
    int s = i % num_buffer_sets;
    fused_add_rms_norm(gpu, alloc, before,
                       std::span<float>(d_in[s], num_elements),
                       std::span<float>(d_residual[s], num_elements),
                       weight, num_rows, epsilon);
  };

  // correctness of rms_norm against a cpu reference over a few rows
  {
    int num_validation_rows = 4;
    launch_rms_norm(0);
    CHECK(cudaDeviceSynchronize());

    std::vector<float> expected(num_elements);
    reference_rms_norm(h_x, h_w, expected, num_validation_rows, epsilon);
    validate_rows(expected, rows_to_host(d_out[0], num_validation_rows), num_validation_rows, "rms_norm");
  }

  // correctness of fused_add_rms_norm against a cpu reference over a few rows
  {
    int num_validation_rows = 4;
    launch_fused(0);
    CHECK(cudaDeviceSynchronize());

    std::vector<float> h_sum(num_elements);
    for(std::size_t i = 0; i < num_elements; ++i) h_sum[i] = h_x[i] + h_residual[i];

    std::vector<float> expected(num_elements);
    reference_rms_norm(h_sum, h_w, expected, num_validation_rows, epsilon);
    validate_rows(expected, rows_to_host(d_in[0], num_validation_rows), num_validation_rows, "fused_add_rms_norm");
    validate_rows(h_sum, rows_to_host(d_residual[0], num_validation_rows), num_validation_rows, "fused_add residual");

    // restore the inputs the fused kernel overwrote
    for(int s = 0; s < num_buffer_sets; ++s)
    {
      to_device(d_in[s], h_x);
      to_device(d_residual[s], h_residual);
    }
  }

  double rms_norm_bytes = 2.0 * num_bytes + double(num_cols) * sizeof(float);
  double fused_bytes = 4.0 * num_bytes + double(num_cols) * sizeof(float);

  report("rms_norm", median_milliseconds_per_launch(10, num_repetitions, num_launches, launch_rms_norm), rms_norm_bytes);
  report("fused_add_rms_norm", median_milliseconds_per_launch(10, num_repetitions, num_launches, launch_fused), fused_bytes);

  // the same two numbers taken the way the sibling tests take them: wall clock, mean over many launches
  int i = 0;
  std::printf("%-20s %.1f GB/s   (wall clock mean, for cross-check)\n", "rms_norm",
              measure_bandwidth_of_invocation_in_gigabytes_per_second(num_launches, rms_norm_bytes, [&]{ launch_rms_norm(i++); }));
  std::printf("%-20s %.1f GB/s   (wall clock mean, for cross-check)\n", "fused_add_rms_norm",
              measure_bandwidth_of_invocation_in_gigabytes_per_second(num_launches, fused_bytes, [&]{ launch_fused(i++); }));

  CHECK(cudaGetLastError());

  return 0;
}
