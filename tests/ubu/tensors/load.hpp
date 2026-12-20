#include <array>
#include <cassert>
#include <concepts>
#include <functional>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>


namespace ns
{

// a type which loads itself with a member function
struct has_load_member_function
{
  constexpr int load() const
  {
    return 13;
  }
};

// a type which loads itself with a free function
struct has_load_free_function {};

constexpr int load(const has_load_free_function&)
{
  return 7;
}

// a vector of constant shape which loads itself with a member function
struct array_with_load_member_function : std::array<int,4>
{
  constexpr int load() const
  {
    return 42;
  }
};

} // end ns


void test_load()
{
  using namespace ubu;

  {
    // test the default with a vector whose elements all exist

    std::array<int,4> numbers = {0, 1, 2, 3};

    auto result = load(numbers);

    static_assert(std::same_as<inplace_vector<int,4>, decltype(result)>);

    assert(4 == result.size());

    for(int i = 0; i < 4; ++i)
    {
      assert(i == result[i]);
    }
  }

  {
    // test the default with a temporary vector

    auto result = load(std::array<int,4>{0, 1, 2, 3});

    static_assert(std::same_as<inplace_vector<int,4>, decltype(result)>);

    assert(4 == result.size());

    for(int i = 0; i < 4; ++i)
    {
      assert(i == result[i]);
    }
  }

  {
    // test the default with a view of a vector

    std::array<int,4> numbers = {0, 1, 2, 3};

    auto result = load(transform(numbers, std::negate{}));

    static_assert(std::same_as<inplace_vector<int,4>, decltype(result)>);

    assert(4 == result.size());

    for(int i = 0; i < 4; ++i)
    {
      assert(-i == result[i]);
    }
  }

  {
    // test the default with a view of vectors which do not have all of their elements

    std::array<int,2> numbers = {1, 2};

    inplace_vector<int,4> a(from_vector_like, std::span(numbers));
    inplace_vector<int,4> b(from_vector_like, std::span(numbers));

    auto result = load(transform(a, b, std::plus{}));

    static_assert(std::same_as<inplace_vector<int,4>, decltype(result)>);

    assert(2 == result.size());
    assert(2 == result[0]);
    assert(4 == result[1]);
    assert(not element_exists(result, 2));
    assert(not element_exists(result, 3));
  }

  {
    // test the default with the columns of a matrix whose last column is incomplete

    std::array<int,6> numbers = {0, 1, 2, 3, 4, 5};

    matrix auto m = compose(std::span<int>(numbers), column_major_layout(std::pair(constant<4>(), 2)));

    auto column_0 = load(slice(m, std::pair(_, 0)));

    static_assert(std::same_as<inplace_vector<int,4>, decltype(column_0)>);

    assert(4 == column_0.size());

    for(int i = 0; i < 4; ++i)
    {
      assert(i == column_0[i]);
    }

    // the elements of the last column come before its holes
    auto column_1 = load(slice(m, std::pair(_, 1)));

    static_assert(std::same_as<inplace_vector<int,4>, decltype(column_1)>);

    assert(2 == column_1.size());
    assert(4 == column_1[0]);
    assert(5 == column_1[1]);
    assert(not element_exists(column_1, 2));
    assert(not element_exists(column_1, 3));
  }

  {
    // test the default with a vector whose elements come before its holes

    std::array<int,4> a = {0, 1, 2, 3};
    std::array<int,4> b = {4, 5, 6, 7};

    auto result = load(concat(a, mask(b, false)));

    static_assert(std::same_as<inplace_vector<int,8>, decltype(result)>);

    assert(4 == result.size());

    for(int i = 0; i < 4; ++i)
    {
      assert(i == result[i]);
    }

    for(int i = 4; i < 8; ++i)
    {
      assert(not element_exists(result, i));
    }
  }

  {
    // test the default with a vector without elements

    std::array<int,4> numbers = {0, 1, 2, 3};

    auto result = load(mask(numbers, false));

    static_assert(std::same_as<inplace_vector<int,4>, decltype(result)>);

    assert(result.empty());
  }

  {
    // test customization via member function

    ns::has_load_member_function x;

    assert(13 == load(x));
    assert(13 == load(ns::has_load_member_function()));
  }

  {
    // test customization via free function

    ns::has_load_free_function x;

    assert(7 == load(x));
    assert(7 == load(ns::has_load_free_function()));
  }

  {
    // test that a customization is preferred to the default

    ns::array_with_load_member_function x{{0, 1, 2, 3}};

    assert(42 == load(x));
  }

  //{
  //  // XXX this fails because the holes of the vector come between its elements
  //  //     the result's size is 6, its elements 2 and 3 were never constructed, and 6 and 7 are out of reach
  //  std::array<int,2> numbers = {0, 1};
  //  inplace_vector<int,4> a(from_vector_like, std::span(numbers));
  //  std::array<int,4> b = {4, 5, 6, 7};

  //  auto result = load(concat(a, b));

  //  assert(0 == result[0]);
  //  assert(1 == result[1]);
  //  assert(not element_exists(result, 2));
  //  assert(not element_exists(result, 3));
  //  assert(4 == result[4]);
  //  assert(5 == result[5]);
  //  assert(6 == result[6]);
  //  assert(7 == result[7]);
  //}

  //{
  //  // XXX this fails because the holes of the vector come before its elements
  //  //     the result's size is 4, and its elements 0 through 3 were never constructed
  //  std::array<int,4> a = {0, 1, 2, 3};
  //  std::array<int,4> b = {4, 5, 6, 7};

  //  auto result = load(concat(mask(a, false), b));

  //  for(int i = 0; i < 4; ++i)
  //  {
  //    assert(not element_exists(result, i));
  //  }

  //  for(int i = 4; i < 8; ++i)
  //  {
  //    assert(i == result[i]);
  //  }
  //}
}
