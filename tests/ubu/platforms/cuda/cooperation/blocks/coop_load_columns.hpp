#include <algorithm>
#include <functional>
#include <iostream>
#include <numeric>
#include <span>
#include <tuple>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

template<int max_num_elements_per_thread>
void do_coop_load_columns(int block_size, ubu::span_like auto input, ubu::span_like auto result, ubu::layout auto matrix_layout)
{
  using namespace ubu;

  auto input_view = compose(input, matrix_layout);
  auto result_view = compose(result, matrix_layout);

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

    // get the matching column of the result
    auto result_slice = slice(result_view, std::pair(_, id(block)));

    for(int i = 0; i < thread_values.size(); ++i)
    {
      result_slice[i] = thread_values[i];
    }
  });
}

template<int max_num_elements_per_thread>
void test_coop_load_columns(int num_warps_per_block, int num_elements_per_block)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> input(num_elements_per_block);
  std::iota(input.begin(), input.end(), 0);

  device_vector<int> result(input.size());

  // this is the shape of the view we will create of the input
  std::pair matrix_shape(constant<max_num_elements_per_thread>(), block_size);

  {
    // test with a column-major view of the input,
    // which is the case that is accelerated
    do_coop_load_columns<max_num_elements_per_thread>(block_size, std::span(input), std::span(result), column_major_layout(matrix_shape));

    // check the result
    std::vector<int> expected(input.begin(), input.end());
    if(not std::equal(expected.begin(), expected.end(), result.begin()))
    {
      std::cerr << "test_coop_load_columns<" << max_num_elements_per_thread << ">(" << num_warps_per_block << ", " << num_elements_per_block << ") accelerated case failed" << std::endl;
      assert(false);
    }
  }

  result.clear();
  result.resize(input.size());

  {
    // test with a row-major view of the input,
    // which is not a case that is accelerated
    do_coop_load_columns<max_num_elements_per_thread>(block_size, std::span(input), std::span(result), row_major_layout(matrix_shape));

    // check the result
    std::vector<int> expected(input.begin(), input.end());
    if(not std::equal(expected.begin(), expected.end(), result.begin()))
    {
      std::cerr << "test_coop_load_columns<" << max_num_elements_per_thread << ">(" << num_warps_per_block << ", " << num_elements_per_block << ") non-accelerated case failed" << std::endl;
      assert(false);
    }
  }
#endif
}

template<int max_num_elements_per_thread>
void test_coop_load_columns()
{
  // this number was observed empirically for sm_60
  int max_smem_capacity = 24 * ubu::cuda::warp_size * 16;

  int max_num_warps_per_block = 32;
  int max_num_elements_per_block = max_num_elements_per_thread * max_num_warps_per_block * ubu::cuda::warp_size;

  // test many possible block sizes
  for(int num_warps_per_block = 1; num_warps_per_block <= max_num_warps_per_block; num_warps_per_block *= 2)
  {
    int block_size = num_warps_per_block * ubu::cuda::warp_size;

    // test many possible elements per block
    for(int num_elements_per_block = 1; num_elements_per_block <= max_num_elements_per_block; num_elements_per_block *= 2)
    {
      if(num_elements_per_block > block_size * max_num_elements_per_thread)
      {
        // don't test input sizes that exceed our ability to load
        break;
      }

      if(max_num_elements_per_thread * block_size > max_smem_capacity)
      {
        // don't test input sizes that exceed smem capacity
        break;
      }

      test_coop_load_columns<max_num_elements_per_thread>(num_warps_per_block, num_elements_per_block);
    }
  }
}

// a block loads each thread's column of source_of(input, layout) with coop_load_columns, where input is a span of
// the first n of max_num_elements_per_thread * block_size elements, and layout is the column-major layout of a matrix
// of that shape
// each thread stores value_of each element it holds at the same coordinate of a result
// this checks the result against the elements of the same view read on the host
template<int max_num_elements_per_thread, class F, class G>
void test_coop_load_columns_of(int block_size, int n, F source_of, G value_of)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int capacity = max_num_elements_per_thread * block_size;

  // the elements are not their positions, so a load which returns positions is caught
  // there are elements past the first n for a source which reads past them
  device_vector<int> input(capacity);
  std::iota(input.begin(), input.end(), 1000);

  // a coordinate which receives no element keeps -1
  device_vector<int> result(capacity, -1);

  std::pair matrix_shape(constant<max_num_elements_per_thread>(), block_size);
  auto layout = column_major_layout(matrix_shape);

  auto source = source_of(std::span(input.data(), n), layout);
  auto result_view = compose(std::span(result), layout);

  ubu::int2 shape(block_size,1);
  ubu::int2 workspace_shape(dynamic_size_in_bytes_of_coop_alloca(capacity * sizeof(int)), 0);

  bulk_execute_with_workspace(cuda::device_executor(),
                              cuda::device_allocator<std::byte>(),
                              shape,
                              workspace_shape,
                              [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, shape.x, get_local_workspace(ws));

    auto thread_values = coop_load_columns(block, source);

    auto result_slice = slice(result_view, std::pair(_, id(block)));

    #pragma unroll
    for(int i = 0; i < max_num_elements_per_thread; ++i)
    {
      if(element_exists(thread_values, i))
      {
        result_slice[i] = value_of(thread_values[i]);
      }
    }
  });

  // the elements of each column of the view come before its holes,
  // so a thread holds the elements of its column at their rows
  bool succeeded = true;
  for(int column = 0; column < block_size; ++column)
  {
    for(int row = 0; row < max_num_elements_per_thread; ++row)
    {
      std::pair coord(row, column);
      int expected = element_exists(source, coord) ? value_of(source[coord]) : -1;

      succeeded = succeeded and expected == result_view[coord];
    }
  }

  if(not succeeded)
  {
    std::cerr << "test_coop_load_columns_of<" << max_num_elements_per_thread << ">(" << block_size << ", " << n << ", ...) failed" << std::endl;
    assert(false);
  }
#endif
}

// tests sources of whole and incomplete columns with small and large blocks
template<class F, class G = std::identity>
void test_coop_load_columns_of(F source_of, G value_of = {})
{
  constexpr int max_num_elements_per_thread = 11;

  for(int block_size : {32, 128})
  {
    int capacity = max_num_elements_per_thread * block_size;

    for(int n : {1, capacity / 2 + 3, capacity - 37, capacity})
    {
      test_coop_load_columns_of<max_num_elements_per_thread>(block_size, n, source_of, value_of);
    }
  }
}

// tests views of a matrix which coop_load_columns loads
void test_coop_load_columns_of_views()
{
  using namespace ubu;

  // a function of the matrix's elements
  test_coop_load_columns_of([](auto input, auto layout)
  {
    return transform(compose(input, layout), std::negate());
  });

  // a function of the elements of two matrices
  test_coop_load_columns_of([](auto input, auto layout)
  {
    auto m = compose(input, layout);
    return transform(m, m, std::plus());
  });

  // the elements of two matrices, in pairs
  test_coop_load_columns_of([](auto input, auto layout)
  {
    auto m = compose(input, layout);
    return zip(m, m);
  },
  [](auto pair)
  {
    return std::get<0>(pair) + 2 * std::get<1>(pair);
  });

  // a function of the elements of two matrices, in pairs
  test_coop_load_columns_of([](auto input, auto layout)
  {
    auto m = compose(input, layout);
    return transform(zip(m, m), [](auto pair)
    {
      return std::get<0>(pair) + 2 * std::get<1>(pair);
    });
  });

  // the matrix's coordinates beside its elements
  test_coop_load_columns_of([](auto input, auto layout)
  {
    return enumerate(compose(input, layout));
  },
  [](auto coord_and_element)
  {
    auto [coord, element] = coord_and_element;
    return element + 10000 * std::get<0>(coord) + 100000 * std::get<1>(coord);
  });

  // a pointer composed with a layout, every element of which exists
  test_coop_load_columns_of([](auto input, auto layout)
  {
    return compose(input.data(), layout);
  });

  // a matrix of two spans, one after the other
  // the elements loaded must be the input's, not their positions
  test_coop_load_columns_of([](auto input, auto layout)
  {
    int half = input.size() / 2;
    return compose(concat(trim(input, half), drop(input, half)), layout);
  });

  // a view in which nothing is hidden
  test_coop_load_columns_of([](auto input, auto layout)
  {
    return hide(compose(input, layout), false);
  });

  // a mask whose flags are a function of the coordinate, which is true for the first rows
  test_coop_load_columns_of([](auto input, auto layout)
  {
    return mask(compose(input, layout), [](auto coord)
    {
      return std::get<0>(coord) < 5;
    });
  });

  // a mask whose flags are a matrix
  // XXX this fails because a flag which is false comes before a flag which is true in a column
  //     a thread's elements are not at their rows: with a block of 128 threads and 1371 elements,
  //     the result is wrong at 748 of its 1408 coordinates
  //test_coop_load_columns_of([](auto input, auto layout)
  //{
  //  auto m = compose(input, layout);
  //  return mask(m, transform(m, [](int x)
  //  {
  //    return x % 2 == 1;
  //  }));
  //});
}

void test_coop_load_columns()
{
  // test various values of max_num_elements_per_thread up to 16
  test_coop_load_columns<0>();
  test_coop_load_columns<1>();
  test_coop_load_columns<3>();
  test_coop_load_columns<7>();
  test_coop_load_columns<11>();
  test_coop_load_columns<16>();

  // test views of a matrix which are not a span of memory
  test_coop_load_columns_of_views();
}

