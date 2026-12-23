#include <array>
#include <cassert>
#include <concepts>
#include <span>
#include <type_traits>
#include <ubu/ubu.hpp>
#include <utility>

template<class V, class P>
concept has_filter = requires(V vec, P pred)
{
  std::forward<V>(vec).filter(pred);
};

void test_inplace_masked_vector()
{
  using namespace ubu;

  static_assert(std::is_trivially_copy_constructible_v<inplace_masked_vector<int,10>>);
  static_assert(std::is_trivially_destructible_v<inplace_masked_vector<int,10>>);
  static_assert(vector_like<inplace_masked_vector<int,10>>);

  {
    // test default construction

    inplace_masked_vector<int,4> vec;

    assert(4 == shape(vec));
    assert(0 == vec.element_count());

    for(int i = 0; i < 4; ++i)
    {
      assert(not element_exists(vec, i));
    }
  }

  {
    // test construction from elements and flags
    // the result has a hole before its first element and a hole between its elements

    std::array<int,4> numbers = {7, 13, 42, 66};
    std::array<bool,4> truths = {false, true, false, true};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    static_assert(std::same_as<inplace_masked_vector<int,4>, decltype(vec)>);

    assert(4 == shape(vec));
    assert(2 == vec.element_count());

    assert(not element_exists(vec, 0));
    assert(element_exists(vec, 1));
    assert(not element_exists(vec, 2));
    assert(element_exists(vec, 3));

    assert(13 == vec[1]);
    assert(66 == vec[3]);
  }

  {
    // test construction from elements whose last elements do not exist
    // a flag without an element does not make an element

    std::array<int,2> numbers = {7, 13};
    std::array<bool,4> truths = {true, true, true, true};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    assert(2 == vec.element_count());

    assert(element_exists(vec, 0));
    assert(element_exists(vec, 1));
    assert(not element_exists(vec, 2));
    assert(not element_exists(vec, 3));

    assert(7 == vec[0]);
    assert(13 == vec[1]);
  }

  {
    // test construction from flags whose last elements do not exist
    // an element without a flag is not kept

    std::array<int,4> numbers = {7, 13, 42, 66};
    std::array<bool,2> truths = {false, true};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    assert(1 == vec.element_count());

    assert(not element_exists(vec, 0));
    assert(element_exists(vec, 1));
    assert(not element_exists(vec, 2));
    assert(not element_exists(vec, 3));

    assert(13 == vec[1]);
  }

  {
    // test construction from loaded elements and loaded flags

    std::array<int,4> numbers = {7, 13, 42, 66};

    inplace_masked_vector vec(load(numbers), load(transform(numbers, [](int x)
    {
      return x % 2 == 0;
    })));

    static_assert(std::same_as<inplace_masked_vector<int,4>, decltype(vec)>);

    assert(2 == vec.element_count());

    assert(not element_exists(vec, 0));
    assert(not element_exists(vec, 1));
    assert(element_exists(vec, 2));
    assert(element_exists(vec, 3));

    assert(42 == vec[2]);
    assert(66 == vec[3]);
  }

  {
    // test copy construction and copy assignment

    std::array<int,4> numbers = {7, 13, 42, 66};
    std::array<bool,4> truths = {false, true, false, true};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    inplace_masked_vector copy = vec;

    assert(2 == copy.element_count());
    assert(not element_exists(copy, 0));
    assert(13 == copy[1]);
    assert(not element_exists(copy, 2));
    assert(66 == copy[3]);

    inplace_masked_vector<int,4> assigned;
    assigned = vec;

    assert(2 == assigned.element_count());
    assert(not element_exists(assigned, 0));
    assert(13 == assigned[1]);
    assert(not element_exists(assigned, 2));
    assert(66 == assigned[3]);
  }

  {
    // test assignment to an element

    std::array<int,4> numbers = {7, 13, 42, 66};
    std::array<bool,4> truths = {false, true, false, true};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    vec[3] = 5;

    assert(2 == vec.element_count());
    assert(13 == vec[1]);
    assert(5 == vec[3]);
  }

  {
    // test store
    // the elements are stored without the hole before them and the hole between them

    std::array<int,4> numbers = {7, 13, 42, 66};
    std::array<bool,4> truths = {false, true, false, true};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    std::array<int,4> destination = {-1, -1, -1, -1};
    auto [first_not_stored, num_stored] = vec.store(std::span(destination));

    assert(13 == destination[0]);
    assert(66 == destination[1]);
    assert(-1 == destination[2]);
    assert(-1 == destination[3]);

    // every element was stored
    assert(4 == first_not_stored);
    assert(2 == num_stored);
  }

  {
    // test store of a vector without elements

    inplace_masked_vector<int,4> vec;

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
    // test store of a vector without holes

    std::array<int,4> numbers = {7, 13, 42, 66};
    std::array<bool,4> truths = {true, true, true, true};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    std::array<int,4> destination = {-1, -1, -1, -1};
    auto [first_not_stored, num_stored] = vec.store(std::span(destination));

    for(int i = 0; i < 4; ++i)
    {
      assert(numbers[i] == destination[i]);
    }

    assert(4 == first_not_stored);
    assert(4 == num_stored);
  }

  {
    // test store to a destination with fewer positions than the vector has elements
    // the elements without a position in the destination are not stored

    std::array<int,4> numbers = {7, 13, 42, 66};
    std::array<bool,4> truths = {true, false, true, true};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    std::array<int,4> destination = {-1, -1, -1, -1};
    auto [first_not_stored, num_stored] = vec.store(std::span<int>(destination.data(), 2));

    assert(7 == destination[0]);
    assert(42 == destination[1]);
    assert(-1 == destination[2]);
    assert(-1 == destination[3]);

    // the store stopped at the vector's last element, which is at position 3
    assert(3 == first_not_stored);
    assert(2 == num_stored);
  }

  {
    // test store to a destination without positions
    // the store stops at the vector's first element, which comes after a hole

    std::array<int,4> numbers = {7, 13, 42, 66};
    std::array<bool,4> truths = {false, true, false, true};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    std::array<int,4> destination = {-1, -1, -1, -1};
    auto [first_not_stored, num_stored] = vec.store(std::span<int>(destination.data(), 0));

    for(int i = 0; i < 4; ++i)
    {
      assert(-1 == destination[i]);
    }

    assert(1 == first_not_stored);
    assert(0 == num_stored);
  }

  {
    // test store to a destination which discards what it is assigned
    // the store stops where it would in a destination which keeps its elements

    std::array<int,4> numbers = {7, 13, 42, 66};
    std::array<bool,4> truths = {true, false, true, true};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    {
      auto [first_not_stored, num_stored] = vec.store(discard(3));

      assert(4 == first_not_stored);
      assert(3 == num_stored);
    }

    {
      auto [first_not_stored, num_stored] = vec.store(discard(2));

      assert(3 == first_not_stored);
      assert(2 == num_stored);
    }
  }

  {
    // test store to a destination which is not a span of memory, and whose elements are not the vector's
    // each element of the destination keeps the second part of the pair it is assigned

    std::array<std::pair<int,int>,4> numbers = {std::pair(0,7), std::pair(1,13), std::pair(2,42), std::pair(3,66)};
    std::array<bool,4> truths = {false, true, false, true};

    inplace_vector<std::pair<int,int>,4> elements(from_vector_like, std::span(numbers));
    inplace_vector<bool,4> flags(from_vector_like, std::span(truths));

    inplace_masked_vector vec(elements, flags);

    std::array<int,4> destination = {-1, -1, -1, -1};
    auto [first_not_stored, num_stored] = vec.store(zip(discard(4), std::span(destination)));

    assert(13 == destination[0]);
    assert(66 == destination[1]);
    assert(-1 == destination[2]);
    assert(-1 == destination[3]);

    assert(4 == first_not_stored);
    assert(2 == num_stored);
  }

  // only an inplace_vector which is going away may be consumed by filter
  static_assert(has_filter<inplace_vector<int,4>&&, bool (*)(int)>);
  static_assert(not has_filter<inplace_vector<int,4>&, bool (*)(int)>);
  static_assert(not has_filter<const inplace_vector<int,4>&, bool (*)(int)>);

  {
    // test inplace_vector::filter
    // the result has a hole before its first element and a hole between its elements

    std::array<int,4> numbers = {8, 13, 42, 67};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));

    inplace_masked_vector vec = std::move(elements).filter([](int x)
    {
      return x % 2 == 1;
    });

    static_assert(std::same_as<inplace_masked_vector<int,4>, decltype(vec)>);

    assert(4 == shape(vec));
    assert(2 == vec.element_count());

    assert(not element_exists(vec, 0));
    assert(element_exists(vec, 1));
    assert(not element_exists(vec, 2));
    assert(element_exists(vec, 3));

    assert(13 == vec[1]);
    assert(67 == vec[3]);
  }

  {
    // test inplace_vector::filter of a vector whose last elements do not exist
    // a position without an element does not get one, whatever the predicate returns

    std::array<int,2> numbers = {7, 13};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));

    inplace_masked_vector vec = std::move(elements).filter([](int)
    {
      return true;
    });

    assert(2 == vec.element_count());

    assert(element_exists(vec, 0));
    assert(element_exists(vec, 1));
    assert(not element_exists(vec, 2));
    assert(not element_exists(vec, 3));

    assert(7 == vec[0]);
    assert(13 == vec[1]);
  }

  {
    // test inplace_vector::filter when no element satisfies the predicate

    std::array<int,4> numbers = {7, 13, 42, 66};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));

    inplace_masked_vector vec = std::move(elements).filter([](int x)
    {
      return x < 0;
    });

    assert(0 == vec.element_count());

    for(int i = 0; i < 4; ++i)
    {
      assert(not element_exists(vec, i));
    }
  }

  {
    // test inplace_vector::filter when every element satisfies the predicate

    std::array<int,4> numbers = {7, 13, 42, 66};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));

    inplace_masked_vector vec = std::move(elements).filter([](int x)
    {
      return x > 0;
    });

    assert(4 == vec.element_count());

    for(int i = 0; i < 4; ++i)
    {
      assert(element_exists(vec, i));
      assert(numbers[i] == vec[i]);
    }
  }

  {
    // test inplace_vector::filter of a vector without elements

    inplace_masked_vector vec = inplace_vector<int,4>().filter([](int)
    {
      return true;
    });

    assert(0 == vec.element_count());
  }

  // only an inplace_masked_vector which is going away may be consumed by filter
  static_assert(has_filter<inplace_masked_vector<int,4>&&, bool (*)(int)>);
  static_assert(not has_filter<inplace_masked_vector<int,4>&, bool (*)(int)>);
  static_assert(not has_filter<const inplace_masked_vector<int,4>&, bool (*)(int)>);

  {
    // test inplace_masked_vector::filter
    // the vector has a hole before its elements, and the result has another between its elements

    std::array<int,4> numbers = {8, 13, 42, 67};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));

    inplace_masked_vector vec = std::move(elements).filter([](int x)
    {
      return 8 < x;
    });

    int num_asked = 0;

    inplace_masked_vector result = std::move(vec).filter([&](int x)
    {
      ++num_asked;
      return x % 2 == 1;
    });

    static_assert(std::same_as<inplace_masked_vector<int,4>, decltype(result)>);

    // the predicate is asked of the vector's three elements, and is not asked of its hole
    assert(3 == num_asked);

    assert(4 == shape(result));
    assert(2 == result.element_count());

    assert(not element_exists(result, 0));
    assert(element_exists(result, 1));
    assert(not element_exists(result, 2));
    assert(element_exists(result, 3));

    assert(13 == result[1]);
    assert(67 == result[3]);
  }

  {
    // test inplace_masked_vector::filter when no element satisfies the predicate

    std::array<int,4> numbers = {8, 13, 42, 67};

    inplace_vector<int,4> elements(from_vector_like, std::span(numbers));

    inplace_masked_vector vec = std::move(elements).filter([](int x)
    {
      return 8 < x;
    });

    inplace_masked_vector result = std::move(vec).filter([](int)
    {
      return false;
    });

    assert(0 == result.element_count());
  }
}
