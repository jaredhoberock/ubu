#include <array>
#include <cassert>
#include <cstdint>
#include <span>
#include <type_traits>
#include <ubu/tensors/vectors/inplace_vector.hpp>
#include <ubu/tensors/views/discard.hpp>
#include <utility>

void test_inplace_vector()
{
  using namespace ubu;

  static_assert(std::is_trivially_copy_constructible_v<inplace_vector<int,10>>);
  static_assert(std::is_trivially_move_constructible_v<inplace_vector<int,10>>);
  static_assert(std::is_trivially_destructible_v<inplace_vector<int,10>>);

  // the size is kept in 32 bits
  static_assert(sizeof(inplace_vector<int,10>) == 10 * sizeof(int) + sizeof(std::uint32_t));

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

  {
    // test store
    // each element is stored at its own position

    std::array<int,3> numbers = {7, 13, 42};

    inplace_vector<int,4> vec(from_vector_like, std::span(numbers));

    std::array<int,4> destination = {-1, -1, -1, -1};
    auto [first_not_stored, num_stored] = vec.store(std::span(destination));

    assert(7 == destination[0]);
    assert(13 == destination[1]);
    assert(42 == destination[2]);
    assert(-1 == destination[3]);

    // every element was stored
    assert(4 == first_not_stored);
    assert(3 == num_stored);
  }

  {
    // test store to a destination with fewer positions than the vector has elements
    // the elements without a position in the destination are not stored

    std::array<int,3> numbers = {7, 13, 42};

    inplace_vector<int,4> vec(from_vector_like, std::span(numbers));

    std::array<int,4> destination = {-1, -1, -1, -1};
    auto [first_not_stored, num_stored] = vec.store(std::span<int>(destination.data(), 2));

    assert(7 == destination[0]);
    assert(13 == destination[1]);
    assert(-1 == destination[2]);
    assert(-1 == destination[3]);

    // the store stopped at the vector's last element, which is at position 2
    assert(2 == first_not_stored);
    assert(2 == num_stored);
  }

  {
    // test store of a vector without elements

    inplace_vector<int,4> vec;

    std::array<int,4> destination = {-1, -1, -1, -1};
    auto [first_not_stored, num_stored] = vec.store(std::span(destination));

    for(int i = 0; i < 4; ++i)
    {
      assert(-1 == destination[i]);
    }

    assert(4 == first_not_stored);
    assert(0 == num_stored);
  }

  {
    // test store to a destination which discards what it is assigned
    // the store stops where it would in a destination which keeps its elements

    std::array<int,3> numbers = {7, 13, 42};

    inplace_vector<int,4> vec(from_vector_like, std::span(numbers));

    {
      auto [first_not_stored, num_stored] = vec.store(discard(4));

      assert(4 == first_not_stored);
      assert(3 == num_stored);
    }

    {
      auto [first_not_stored, num_stored] = vec.store(discard(2));

      assert(2 == first_not_stored);
      assert(2 == num_stored);
    }
  }
}
