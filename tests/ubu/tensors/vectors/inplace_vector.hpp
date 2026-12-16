#include <array>
#include <cassert>
#include <span>
#include <type_traits>
#include <ubu/tensors/vectors/inplace_vector.hpp>
#include <utility>

void test_inplace_vector()
{
  using namespace ubu;

  static_assert(std::is_trivially_copy_constructible_v<inplace_vector<int,10>>);
  static_assert(std::is_trivially_move_constructible_v<inplace_vector<int,10>>);
  static_assert(std::is_trivially_destructible_v<inplace_vector<int,10>>);

  {
    // test default construction

    inplace_vector<int,4> vec;

    assert(vec.empty());
  }

  {
    // test construction from a view

    std::array<int,2> numbers = {7, 13};

    inplace_vector<int,4> vec(from_vector_like, std::span(numbers));

    assert(2 == vec.size());
    assert(7 == vec[0]);
    assert(13 == vec[1]);
    assert(13 == vec.back());

    // the elements after the last do not exist
    assert(4 == shape(vec));
    assert(element_exists(vec, 0));
    assert(element_exists(vec, 1));
    assert(not element_exists(vec, 2));
    assert(not element_exists(vec, 3));
  }

  {
    // test construction from a size and a value

    inplace_vector<int,4> vec(1, 7);

    assert(1 == vec.size());
    assert(7 == vec.back());
    assert(element_exists(vec, 0));
    assert(not element_exists(vec, 1));

    inplace_vector<int,4> empty_vec(0, 7);

    assert(empty_vec.empty());
    assert(not element_exists(empty_vec, 0));
  }

  {
    // test construction from a pair of iterators

    std::array<int,3> numbers = {0, 1, 2};

    inplace_vector<int,4> vec(numbers.begin(), numbers.end());

    assert(3 == vec.size());

    for(int i = 0; i < 3; ++i)
    {
      assert(element_exists(vec, i));
      assert(i == vec[i]);
    }

    assert(not element_exists(vec, 3));
  }
}
