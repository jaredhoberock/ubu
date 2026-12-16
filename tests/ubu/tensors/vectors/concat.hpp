#include <array>
#include <cassert>
#include <ubu/ubu.hpp>
#include <vector>

void test_concat()
{
  using namespace ubu;

  {
    // test two vectors of different sizes

    std::vector<int> a = {0, 1, 2};
    std::vector<int> b = {3, 4};

    auto result = concat(a, b);

    static_assert(vector_like<decltype(result)>);

    assert(5 == shape(result));
    assert(5 == size(result));

    for(int i = 0; i < 5; ++i)
    {
      assert(element_exists(result, i));
      assert(i == result[i]);
    }
  }

  {
    // test two arrays whose sizes are constants

    std::array<int,3> a = {0, 1, 2};
    std::array<int,2> b = {3, 4};

    auto result = concat(a, b);

    assert(5 == shape(result));

    for(int i = 0; i < 5; ++i)
    {
      assert(i == result[i]);
    }
  }

  {
    // test that an empty vector adds nothing

    std::vector<int> a = {0, 1, 2};
    std::vector<int> empty;

    auto empty_first = concat(empty, a);
    auto empty_last = concat(a, empty);

    assert(3 == shape(empty_first));
    assert(3 == shape(empty_last));

    for(int i = 0; i < 3; ++i)
    {
      assert(i == empty_first[i]);
      assert(i == empty_last[i]);
    }
  }

  {
    // test that an assignment to an element of the result assigns to an element of a or of b

    std::vector<int> a = {0, 1, 2};
    std::vector<int> b = {3, 4};

    auto result = concat(a, b);

    for(int i = 0; i < 5; ++i)
    {
      result[i] = 10 + i;
    }

    assert((std::vector<int>{10, 11, 12}) == a);
    assert((std::vector<int>{13, 14}) == b);
  }

  {
    // test that the elements of a that do not exist do not exist in the result

    std::vector<int> a = {0, 1, 2};
    std::vector<int> b = {3, 4};

    auto result = concat(mask(a, false), b);

    assert(5 == shape(result));

    for(int i = 0; i < 3; ++i)
    {
      assert(not element_exists(result, i));
    }

    for(int i = 3; i < 5; ++i)
    {
      assert(element_exists(result, i));
      assert(i == result[i]);
    }
  }

  {
    // test the concatenation of a concatenation

    std::vector<int> a = {0, 1, 2};
    std::vector<int> b = {3, 4};
    std::vector<int> c = {5};

    auto result = concat(concat(a, b), c);

    assert(6 == shape(result));

    for(int i = 0; i < 6; ++i)
    {
      assert(i == result[i]);
    }
  }
}

