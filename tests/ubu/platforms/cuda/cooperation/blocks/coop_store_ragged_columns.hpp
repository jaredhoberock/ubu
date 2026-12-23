#include <algorithm>
#include <cassert>
#include <cstddef>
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
// the destination has room for no more than room of them
//
// the block's destination is destination_of(output), where output is a span of the result's elements which have room
template<int max_num_elements_per_thread, class F>
void test_coop_store_ragged_columns_of_inplace_masked_vector(int num_warps_per_block, int num_elements_per_block, int room, F destination_of)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> input = make_coop_store_ragged_columns_input(num_elements_per_block);
  device_vector<int> result(input.size(), -1);

  // what each thread receives from coop_store_ragged_columns
  device_vector<int> first_not_copied(block_size, -1);
  device_vector<int> num_copied(block_size, -1);

  std::pair matrix_shape(constant<max_num_elements_per_thread>(), block_size);
  auto input_view = compose(std::span(input), column_major_layout(matrix_shape));
  std::span result_view(result.data(), result.size());
  std::span first_not_copied_view(first_not_copied.data(), first_not_copied.size());
  std::span num_copied_view(num_copied.data(), num_copied.size());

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

    inplace_masked_vector this_column = coop_load_columns(block, input_view).filter(is_odd);

    int this_column_size = this_column.element_count();
    auto [carry_in, sum] = coop_exclusive_scan_and_fold(block, std::optional(this_column_size), std::plus());

    auto destination = destination_of(result_view.first(std::min(sum.value_or(0), room)));

    auto [in, out] = coop_store_ragged_columns(block, this_column, carry_in.value_or(0), destination);

    first_not_copied_view[coord.x] = in;
    num_copied_view[coord.x] = out;
  });

  // the columns of the input are in the order of the threads, so the result is the odd numbers in the input's order,
  // as many as there is room for
  // the rest of the result is untouched
  std::vector<int> expected;
  std::vector<int> expected_first_not_copied(block_size, max_num_elements_per_thread);
  std::vector<int> expected_num_copied(block_size, 0);

  for(int thread = 0; thread < block_size; ++thread)
  {
    for(int i = 0; i < max_num_elements_per_thread; ++i)
    {
      // the position in the input of element i of this thread's column
      std::size_t position = std::size_t(thread) * max_num_elements_per_thread + i;

      if(position < input.size() and is_odd(input[position]))
      {
        if(expected.size() < std::size_t(room))
        {
          expected.push_back(input[position]);
          ++expected_num_copied[thread];
        }
        else if(expected_first_not_copied[thread] == max_num_elements_per_thread)
        {
          expected_first_not_copied[thread] = i;
        }
      }
    }
  }

  expected.resize(input.size(), -1);

  if(not std::equal(expected.begin(), expected.end(), result.begin())
     or not std::equal(expected_first_not_copied.begin(), expected_first_not_copied.end(), first_not_copied.begin())
     or not std::equal(expected_num_copied.begin(), expected_num_copied.end(), num_copied.begin()))
  {
    std::cerr << "test_coop_store_ragged_columns_of_inplace_masked_vector<" << max_num_elements_per_thread << ">(" << num_warps_per_block << ", " << num_elements_per_block << ", " << room << ") failed" << std::endl;
    assert(false);
  }
#endif
}

// each thread's column is the first few numbers of its column of a matrix of consecutive numbers
// the number kept differs from thread to thread
// the destination has room for no more than room of them
//
// the block's destination is destination_of(output), where output is a span of the result's elements which have room
template<int max_num_elements_per_thread, class F>
void test_coop_store_ragged_columns_of_inplace_vector(int num_warps_per_block, int room, F destination_of)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> result(max_num_elements_per_thread * block_size, -1);

  // what each thread receives from coop_store_ragged_columns
  device_vector<int> first_not_copied(block_size, -1);
  device_vector<int> num_copied(block_size, -1);

  std::span result_view(result.data(), result.size());
  std::span first_not_copied_view(first_not_copied.data(), first_not_copied.size());
  std::span num_copied_view(num_copied.data(), num_copied.size());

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

    auto destination = destination_of(result_view.first(std::min(sum.value_or(0), room)));

    auto [in, out] = coop_store_ragged_columns(block, this_column, carry_in.value_or(0), destination);

    first_not_copied_view[coord.x] = in;
    num_copied_view[coord.x] = out;
  });

  // the rest of the result is untouched
  std::vector<int> expected;
  std::vector<int> expected_first_not_copied(block_size, max_num_elements_per_thread);
  std::vector<int> expected_num_copied(block_size, 0);

  for(int thread = 0; thread < block_size; ++thread)
  {
    int num_kept = thread % (max_num_elements_per_thread + 1);

    for(int i = 0; i < num_kept; ++i)
    {
      if(expected.size() < std::size_t(room))
      {
        expected.push_back(thread * max_num_elements_per_thread + i);
        ++expected_num_copied[thread];
      }
      else if(expected_first_not_copied[thread] == max_num_elements_per_thread)
      {
        expected_first_not_copied[thread] = i;
      }
    }
  }

  expected.resize(result.size(), -1);

  if(not std::equal(expected.begin(), expected.end(), result.begin())
     or not std::equal(expected_first_not_copied.begin(), expected_first_not_copied.end(), first_not_copied.begin())
     or not std::equal(expected_num_copied.begin(), expected_num_copied.end(), num_copied.begin()))
  {
    std::cerr << "test_coop_store_ragged_columns_of_inplace_vector<" << max_num_elements_per_thread << ">(" << num_warps_per_block << ", " << room << ") failed" << std::endl;
    assert(false);
  }
#endif
}

template<int max_num_elements_per_thread>
void test_coop_store_ragged_columns()
{
  using namespace ubu;

  // a destination which is a span of memory
  auto span = [](auto output)
  {
    return output;
  };

  // the same elements in two parts, one after the other, which is not a span of memory
  auto two_parts = [](auto output)
  {
    int half = output.size() / 2;
    return concat(trim(output, half), drop(output, half));
  };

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
      // test room for every element, for none, for one, and for some
      for(int room : {max_num_elements_per_thread * block_size, 0, 1, max_num_elements_per_thread * block_size / 5})
      {
        test_coop_store_ragged_columns_of_inplace_vector<max_num_elements_per_thread>(num_warps_per_block, room, span);
        test_coop_store_ragged_columns_of_inplace_vector<max_num_elements_per_thread>(num_warps_per_block, room, two_parts);
      }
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

      // test room for every element, for none, for one, and for some
      for(int room : {num_elements_per_block, 0, 1, num_elements_per_block / 3})
      {
        test_coop_store_ragged_columns_of_inplace_masked_vector<max_num_elements_per_thread>(num_warps_per_block, num_elements_per_block, room, span);
        test_coop_store_ragged_columns_of_inplace_masked_vector<max_num_elements_per_thread>(num_warps_per_block, num_elements_per_block, room, two_parts);
      }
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

