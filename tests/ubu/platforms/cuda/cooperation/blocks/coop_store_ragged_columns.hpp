#include <algorithm>
#include <cassert>
#include <functional>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// returns numbers whose parities do not follow a pattern
inline device_vector<int> make_coop_store_ragged_columns_input(int n)
{
  device_vector<int> result(n);
  for(int i = 0; i < n; ++i)
  {
    result[i] = int((i * 2654435761u) >> 7);
  }

  return result;
}

// each thread's column is the odd numbers of its column of the input, with holes where the even numbers were
template<int max_num_elements_per_thread>
void test_coop_store_ragged_columns_of_inplace_masked_vector(int num_warps_per_block, int num_elements_per_block)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> input = make_coop_store_ragged_columns_input(num_elements_per_block);
  device_vector<int> result(input.size(), -1);

  std::pair matrix_shape(constant<max_num_elements_per_thread>(), block_size);
  auto input_view = compose(std::span(input), column_major_layout(matrix_shape));
  std::span result_view(result.data(), result.size());

  auto is_odd = [](int x)
  {
    return x % 2 != 0;
  };

  ubu::int2 shape(block_size,1);
  ubu::int2 workspace_shape(dynamic_size_in_bytes_of_coop_alloca(max_num_elements_per_thread * block_size * sizeof(int)), 0);

  bulk_execute_with_workspace(cuda::device_executor(),
                              cuda::device_allocator<std::byte>(),
                              shape,
                              workspace_shape,
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, shape.x, get_local_workspace(ws));

    inplace_vector thread_values = coop_load_columns(block, input_view);
    inplace_masked_vector this_column(thread_values, load(transform(thread_values, is_odd)));

    int this_column_size = this_column.element_count();
    auto [carry_in, sum] = coop_exclusive_scan_and_fold(block, std::optional(this_column_size), std::plus());

    coop_store_ragged_columns(block, this_column, carry_in.value_or(0), result_view.first(sum.value_or(0)));
  });

  // the columns of the input are in the order of the threads, so the result is the odd numbers in the input's order
  // the rest of the result is untouched
  std::vector<int> expected;
  std::copy_if(input.begin(), input.end(), std::back_inserter(expected), is_odd);
  expected.resize(input.size(), -1);

  if(not std::equal(expected.begin(), expected.end(), result.begin()))
  {
    std::cerr << "test_coop_store_ragged_columns_of_inplace_masked_vector<" << max_num_elements_per_thread << ">(" << num_warps_per_block << ", " << num_elements_per_block << ") failed" << std::endl;
    assert(false);
  }
#endif
}

// each thread's column is the first few numbers of its column of a matrix of consecutive numbers
// the number kept differs from thread to thread
template<int max_num_elements_per_thread>
void test_coop_store_ragged_columns_of_inplace_vector(int num_warps_per_block)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> result(max_num_elements_per_thread * block_size, -1);
  std::span result_view(result.data(), result.size());

  ubu::int2 shape(block_size,1);
  ubu::int2 workspace_shape(dynamic_size_in_bytes_of_coop_alloca(max_num_elements_per_thread * block_size * sizeof(int)), 0);

  bulk_execute_with_workspace(cuda::device_executor(),
                              cuda::device_allocator<std::byte>(),
                              shape,
                              workspace_shape,
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, shape.x, get_local_workspace(ws));

    int num_kept = coord.x % (max_num_elements_per_thread + 1);

    inplace_vector<int,max_num_elements_per_thread> this_column(num_kept, 0);

    #pragma unroll
    for(int i = 0; i < max_num_elements_per_thread; ++i)
    {
      if(i < num_kept)
      {
        this_column[i] = coord.x * max_num_elements_per_thread + i;
      }
    }

    auto [carry_in, sum] = coop_exclusive_scan_and_fold(block, std::optional(num_kept), std::plus());

    coop_store_ragged_columns(block, this_column, carry_in.value_or(0), result_view.first(sum.value_or(0)));
  });

  // the rest of the result is untouched
  std::vector<int> expected;
  for(int thread = 0; thread < block_size; ++thread)
  {
    int num_kept = thread % (max_num_elements_per_thread + 1);

    for(int i = 0; i < num_kept; ++i)
    {
      expected.push_back(thread * max_num_elements_per_thread + i);
    }
  }
  expected.resize(result.size(), -1);

  if(not std::equal(expected.begin(), expected.end(), result.begin()))
  {
    std::cerr << "test_coop_store_ragged_columns_of_inplace_vector<" << max_num_elements_per_thread << ">(" << num_warps_per_block << ") failed" << std::endl;
    assert(false);
  }
#endif
}

template<int max_num_elements_per_thread>
void test_coop_store_ragged_columns()
{
  // this number was observed empirically for sm_60
  int max_smem_capacity = 24 * ubu::cuda::warp_size * 16;

  int max_num_warps_per_block = 32;
  int max_num_elements_per_block = max_num_elements_per_thread * max_num_warps_per_block * ubu::cuda::warp_size;

  // test many possible block sizes
  for(int num_warps_per_block = 1; num_warps_per_block <= max_num_warps_per_block; num_warps_per_block *= 2)
  {
    int block_size = num_warps_per_block * ubu::cuda::warp_size;

    if(max_num_elements_per_thread * block_size <= max_smem_capacity)
    {
      test_coop_store_ragged_columns_of_inplace_vector<max_num_elements_per_thread>(num_warps_per_block);
    }

    // test many possible elements per block
    for(int num_elements_per_block = 1; num_elements_per_block <= max_num_elements_per_block; num_elements_per_block *= 2)
    {
      if(num_elements_per_block > block_size * max_num_elements_per_thread)
      {
        // don't test input sizes that exceed our ability to store
        break;
      }

      if(max_num_elements_per_thread * block_size > max_smem_capacity)
      {
        // don't test input sizes that exceed smem capacity
        break;
      }

      test_coop_store_ragged_columns_of_inplace_masked_vector<max_num_elements_per_thread>(num_warps_per_block, num_elements_per_block);
    }
  }
}

void test_coop_store_ragged_columns()
{
  // test various values of max_num_elements_per_thread up to 16
  test_coop_store_ragged_columns<1>();
  test_coop_store_ragged_columns<3>();
  test_coop_store_ragged_columns<7>();
  test_coop_store_ragged_columns<11>();
  test_coop_store_ragged_columns<16>();
}

