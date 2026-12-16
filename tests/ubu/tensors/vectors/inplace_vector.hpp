#include <array>
#include <cassert>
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
    // test push_back

    inplace_vector<int,4> vec;

    assert(vec.empty());

    vec.push_back(7);

    assert(1 == vec.size());
    assert(7 == vec.back());

    int value = 13;
    vec.push_back(value);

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
    // test emplace_back

    inplace_vector<std::pair<int,int>,4> vec;

    std::pair<int,int>& result = vec.emplace_back(7, 13);

    assert(1 == vec.size());
    assert(&result == &vec[0]);
    assert(7 == vec[0].first);
    assert(13 == vec[0].second);
  }

  {
    // test pop_back

    inplace_vector<int,4> vec;

    vec.push_back(7);
    vec.push_back(13);
    vec.pop_back();

    assert(1 == vec.size());
    assert(7 == vec.back());
    assert(not element_exists(vec, 1));

    vec.pop_back();

    assert(vec.empty());
    assert(not element_exists(vec, 0));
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
