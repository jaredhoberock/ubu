#include <cassert>
#include <iostream>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// tests that each element is visited once: n elements as a vector, and as a matrix of num_rows rows
// whose last column has elements that do not exist when num_rows does not divide n
void test_coop_for_each(int num_warps_per_block, int n, int num_rows)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> vector_visits(n, 0);
  std::span vector_view(vector_visits.data(), vector_visits.size());

  device_vector<int> matrix_visits(n, 0);
  std::span matrix_view(matrix_visits.data(), matrix_visits.size());

  bulk_execute(cuda::device_executor(), ubu::int2(block_size, 1), [=](ubu::int2 coord)
  {
    cuda::block_workspace workspace;
    basic_cooperator block(coord.x, block_size, workspace);

    coop_for_each(block, vector_view, [](int& num_visits)
    {
      num_visits += 1;
    });

    auto matrix = reshape(matrix_view, std::pair(num_rows, ceil_div(n, num_rows)));

    coop_for_each(block, matrix, [](int& num_visits)
    {
      num_visits += 1;
    });
  });

  for(int i = 0; i < n; ++i)
  {
    if(vector_visits[i] != 1 or matrix_visits[i] != 1)
    {
      std::cerr << "test_coop_for_each(" << num_warps_per_block << ", " << n << ", " << num_rows << ") failed" << std::endl;
      assert(false);
    }
  }
#endif
}

// tests that each element of a window of a vector that is not a span is visited once, and that no element past the window is visited:
// the window is the first num_elements of n elements, enumerated
void test_coop_for_each_of_window(int num_warps_per_block, int n, int num_elements)
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = num_warps_per_block * cuda::warp_size;

  device_vector<int> visits(n, 0);
  std::span view(visits.data(), visits.size());

  bulk_execute(cuda::device_executor(), ubu::int2(block_size, 1), [=](ubu::int2 coord)
  {
    cuda::block_workspace workspace;
    basic_cooperator block(coord.x, block_size, workspace);

    coop_for_each(block, trim(enumerate(view), num_elements), [](auto index_and_num_visits)
    {
      auto&& [index, num_visits] = index_and_num_visits;

      num_visits += 1;
    });
  });

  for(int i = 0; i < n; ++i)
  {
    int expected = i < num_elements ? 1 : 0;

    if(visits[i] != expected)
    {
      std::cerr << "test_coop_for_each_of_window(" << num_warps_per_block << ", " << n << ", " << num_elements << ") failed" << std::endl;
      assert(false);
    }
  }
#endif
}

void test_coop_for_each()
{
  for(int num_warps_per_block : {1, 3, 32})
  {
    for(int n : {1, 31, 32, 33, 1000, 4097})
    {
      for(int num_rows : {1, 7, 64})
      {
        test_coop_for_each(num_warps_per_block, n, num_rows);
      }

      // a window of two thirds of the elements
      test_coop_for_each_of_window(num_warps_per_block, n, n - n / 3);
    }
  }
}

