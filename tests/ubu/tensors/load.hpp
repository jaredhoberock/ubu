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

// a function which counts its calls
struct counted_identity
{
  int* num_calls;

  constexpr int operator()(int x) const
  {
    ++*num_calls;
    return x;
  }
};

// a predicate which counts its calls
struct counted_is_odd
{
  int* num_calls;

  constexpr bool operator()(int x) const
  {
    ++*num_calls;
    return x % 2 == 1;
  }
};

} // end ns


// tests load of views of a vector of the six elements 10, 11, 12, 13, 14, 15
// the elements are not their positions, so a load which returns positions is caught
template<class V>
void test_load_of_views(V& vector)
{
  using namespace ubu;

  {
    // test a view in which nothing is hidden, and a view in which everything is

    auto all_of_it = load(hide(vector, false));
    auto none_of_it = load(hide(vector, true));

    for(int i = 0; i < 6; ++i)
    {
      assert(element_exists(all_of_it, i));
      assert(10 + i == all_of_it[i]);

      assert(not element_exists(none_of_it, i));
    }
  }

  {
    // test a gather: the elements are the vector's at the indices, not the indices

    std::array<int,6> indices = {5, 4, 3, 2, 1, 0};

    auto result = load(compose(vector, trim(std::span(indices), 6_c)));

    for(int i = 0; i < 6; ++i)
    {
      assert(element_exists(result, i));
      assert(15 - i == result[i]);
    }
  }

  {
    // test a view which changes the elements

    auto result = load(transform(vector, [](int x)
    {
      return x + 100;
    }));

    for(int i = 0; i < 6; ++i)
    {
      assert(element_exists(result, i));
      assert(110 + i == result[i]);
    }
  }

  {
    // test a view in which nothing is hidden of a mask whose elements come before its holes

    std::array<bool,6> flags = {true, true, true, true, false, false};

    auto result = load(hide(mask(vector, flags), false));

    for(int i = 0; i < 4; ++i)
    {
      assert(element_exists(result, i));
      assert(10 + i == result[i]);
    }

    assert(not element_exists(result, 4));
    assert(not element_exists(result, 5));
  }

  {
    // test a view of the elements which satisfy a predicate, whose holes come between its elements

    auto result = load(filter(vector, [](int x)
    {
      return x % 2 == 1;
    }));

    static_assert(std::same_as<inplace_masked_vector<int,6>, decltype(result)>);

    for(int i = 0; i < 6; ++i)
    {
      assert((i % 2 == 1) == element_exists(result, i));
    }

    assert(11 == result[1]);
    assert(13 == result[3]);
    assert(15 == result[5]);
  }

  {
    // test a view of such a view: an element is held when it satisfies both predicates

    auto odd = filter(vector, [](int x)
    {
      return x % 2 == 1;
    });

    auto result = load(filter(odd, [](int x)
    {
      return 12 < x;
    }));

    for(int i = 0; i < 6; ++i)
    {
      assert((i == 3 or i == 5) == element_exists(result, i));
    }

    assert(13 == result[3]);
    assert(15 == result[5]);
  }

  {
    // test a predicate of elements which a function computes

    auto changed = transform(vector, [](int x)
    {
      return x + 100;
    });

    auto result = load(filter(changed, [](int x)
    {
      return x % 2 == 1;
    }));

    for(int i = 0; i < 6; ++i)
    {
      assert((i % 2 == 1) == element_exists(result, i));
    }

    assert(111 == result[1]);
    assert(113 == result[3]);
    assert(115 == result[5]);
  }

  {
    // test a predicate of a view in which everything is hidden

    auto result = load(filter(hide(vector, true), [](int)
    {
      return true;
    }));

    for(int i = 0; i < 6; ++i)
    {
      assert(not element_exists(result, i));
    }
  }
}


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

    auto result = load(concat(a, hide(b, true)));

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

    auto result = load(hide(numbers, true));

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

  {
    // test views of an array

    std::array<int,6> numbers = {10, 11, 12, 13, 14, 15};

    test_load_of_views(numbers);
  }

  {
    // test views of a window of constant shape of a span, which has its own element_exists

    std::array<int,6> numbers = {10, 11, 12, 13, 14, 15};

    auto vector = trim(std::span(numbers), 6_c);

    test_load_of_views(vector);
  }

  {
    // test views of an inplace_vector, which has its own element_exists

    std::array<int,6> numbers = {10, 11, 12, 13, 14, 15};

    inplace_vector<int,6> vector(from_vector_like, std::span(numbers));

    test_load_of_views(vector);
  }

  {
    // test a view in which nothing is hidden of a vector of more than 64 elements

    std::array<int,100> numbers{};

    auto result = load(hide(numbers, false));

    for(int i = 0; i < 100; ++i)
    {
      assert(element_exists(result, i));
    }
  }

  {
    // test that load of a view of the elements which satisfy a predicate
    // computes each element once and asks the predicate of it once

    int num_computed = 0;
    int num_asked = 0;

    std::array<int,6> numbers = {10, 11, 12, 13, 14, 15};

    auto computed = transform(numbers, ns::counted_identity{&num_computed});

    auto result = load(filter(computed, ns::counted_is_odd{&num_asked}));

    assert(6 == num_computed);
    assert(6 == num_asked);

    assert(element_exists(result, 1));
    assert(11 == result[1]);
  }

  {
    // test a column of a matrix of the elements which satisfy a predicate

    std::array<int,6> numbers = {10, 11, 12, 13, 14, 15};

    // 2 rows and 3 columns
    auto matrix = reshape(std::span(numbers), std::pair(2_c, 3));

    auto odd = filter(matrix, [](int x)
    {
      return x % 2 == 1;
    });

    // column 1 of the matrix is 12, 13
    auto result = load(slice(odd, std::pair(_, 1)));

    static_assert(std::same_as<inplace_masked_vector<int,2>, decltype(result)>);

    assert(not element_exists(result, 0));
    assert(element_exists(result, 1));
    assert(13 == result[1]);
  }

  //{
  //  // XXX this fails because the holes of the view come between its elements
  //  //     the result's size is 3, its elements 0 and 2 were never constructed, and 13 and 15 are out of reach
  //  std::array<int,6> numbers = {10, 11, 12, 13, 14, 15};

  //  auto result = load(mask(numbers, [](int i)
  //  {
  //    return i % 2 == 1;
  //  }));

  //  for(int i = 0; i < 6; ++i)
  //  {
  //    if(i % 2 == 1)
  //    {
  //      assert(10 + i == result[i]);
  //    }
  //    else
  //    {
  //      assert(not element_exists(result, i));
  //    }
  //  }
  //}

  //{
  //  // XXX this fails because a flag which is false comes before a flag which is true
  //  //     the result's size is 3, its element 1 was never constructed, and 13 is out of reach
  //  std::array<int,6> numbers = {10, 11, 12, 13, 14, 15};
  //  std::array<bool,6> flags = {true, false, true, true, false, false};

  //  auto result = load(mask(numbers, flags));

  //  assert(10 == result[0]);
  //  assert(not element_exists(result, 1));
  //  assert(12 == result[2]);
  //  assert(13 == result[3]);
  //  assert(not element_exists(result, 4));
  //  assert(not element_exists(result, 5));
  //}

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

  //  auto result = load(concat(hide(a, true), b));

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
