#include <array>
#include <cassert>
#include <functional>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>


namespace ns
{

// the function x -> a*x + b
struct affine
{
  int a;
  int b;

  constexpr bool operator==(const affine&) const = default;
};

// an associative operation which is not commutative: the function which applies f and then g
struct then
{
  constexpr affine operator()(affine f, affine g) const
  {
    return {f.a * g.a, f.b * g.a + g.b};
  }
};

// an operation on integers whose identity is not int(): the larger of two numbers
struct larger
{
  constexpr int operator()(int a, int b) const
  {
    return a < b ? b : a;
  }
};

// an addition which counts its calls
struct counted_plus
{
  int* num_calls;

  constexpr int operator()(int a, int b) const
  {
    ++*num_calls;
    return a + b;
  }
};

constexpr std::array<affine,5> functions = {{ {2,1}, {3,5}, {1,7}, {5,2}, {2,3} }};

} // end ns


void test_inplace_inclusive_scan()
{
  using namespace ubu;

  {
    // a span of numbers
    std::array<int,5> numbers = {1, 2, 3, 4, 5};

    inplace_inclusive_scan(std::span(numbers), std::plus{});

    assert((numbers == std::array<int,5>{1, 3, 6, 10, 15}));
  }

  {
    // an operation which is not commutative combines the elements in their order
    std::array<ns::affine,5> scanned = ns::functions;

    inplace_inclusive_scan(std::span(scanned), ns::then{});

    ns::affine expected = ns::functions[0];
    assert(scanned[0] == expected);

    for(int i = 1; i < 5; ++i)
    {
      expected = ns::then{}(expected, ns::functions[i]);
      assert(scanned[i] == expected);
    }
  }

  {
    // a vector which holds fewer elements than its shape has positions
    std::array<int,3> numbers = {4, 1, 2};
    inplace_vector<int,8> vec(from_vector_like, std::span(numbers));

    int num_calls = 0;
    inplace_inclusive_scan(vec, ns::counted_plus{&num_calls});

    assert(vec.size() == 3);
    assert(vec[0] == 4);
    assert(vec[1] == 5);
    assert(vec[2] == 7);

    // the operation is called once for each element after the first, and not for a position without an element
    assert(num_calls == 2);
  }

  {
    // a full vector
    std::array<int,4> numbers = {4, 1, 2, 3};
    inplace_vector<int,4> vec(from_vector_like, std::span(numbers));

    inplace_inclusive_scan(vec, std::plus{});

    assert(vec.size() == 4);
    assert(vec[0] == 4);
    assert(vec[1] == 5);
    assert(vec[2] == 7);
    assert(vec[3] == 10);
  }

  {
    // a single element is its own scan
    std::array<int,1> numbers = {7};

    inplace_inclusive_scan(std::span(numbers), std::plus{});

    assert(numbers[0] == 7);
  }

  {
    // an empty vector
    inplace_vector<int,4> vec;

    inplace_inclusive_scan(vec, std::plus{});

    assert(vec.size() == 0);
  }
}


void test_inclusive_scan()
{
  using namespace ubu;

  {
    // one vector into another
    std::array<int,5> source = {1, 2, 3, 4, 5};
    std::array<int,5> destination = {};

    int result = inclusive_scan(std::span(source), std::span(destination), 10, std::plus{});

    assert((destination == std::array<int,5>{11, 13, 16, 20, 25}));
    assert(result == 25);

    // the source is as it was
    assert((source == std::array<int,5>{1, 2, 3, 4, 5}));
  }

  {
    // a vector into itself
    std::array<int,5> numbers = {1, 2, 3, 4, 5};

    int result = inclusive_scan(std::span(numbers), std::span(numbers), 10, std::plus{});

    assert((numbers == std::array<int,5>{11, 13, 16, 20, 25}));
    assert(result == 25);
  }

  {
    // init is the first operand, and the elements are combined in their order
    std::array<ns::affine,5> destination = {};
    ns::affine init{7,11};

    ns::affine result = inclusive_scan(std::span(ns::functions), std::span(destination), init, ns::then{});

    ns::affine expected = init;
    for(int i = 0; i < 5; ++i)
    {
      expected = ns::then{}(expected, ns::functions[i]);
      assert(destination[i] == expected);
    }

    assert(result == expected);
  }

  {
    // init need not be the identity of the operation, and int() need not be either
    std::array<int,5> source = {-9, -3, -7, -1, -4};
    std::array<int,5> destination = {};

    int result = inclusive_scan(std::span(source), std::span(destination), -5, ns::larger{});

    assert((destination == std::array<int,5>{-5, -3, -3, -1, -1}));
    assert(result == -1);
  }

  {
    // an empty source: the result is init, and nothing is written
    std::array<int,3> destination = {13, 13, 13};

    int result = inclusive_scan(std::span<int>(), std::span(destination), 10, std::plus{});

    assert(result == 10);
    assert((destination == std::array<int,3>{13, 13, 13}));
  }

  {
    // a destination with more positions than the source has elements: the positions past the source are as they were
    std::array<int,3> source = {1, 2, 3};
    std::array<int,5> destination = {13, 13, 13, 13, 13};

    int result = inclusive_scan(std::span(source), std::span(destination), 0, std::plus{});

    assert(result == 6);
    assert((destination == std::array<int,5>{1, 3, 6, 13, 13}));
  }

  {
    // a source which holds fewer elements than its shape has positions
    std::array<int,3> numbers = {4, 1, 2};
    inplace_vector<int,8> source(from_vector_like, std::span(numbers));
    std::array<int,5> destination = {13, 13, 13, 13, 13};

    int num_calls = 0;
    int result = inclusive_scan(source, std::span(destination), 100, ns::counted_plus{&num_calls});

    assert(result == 107);
    assert((destination == std::array<int,5>{104, 105, 107, 13, 13}));

    // the operation is called once for each element, and not for a position without an element
    assert(num_calls == 3);
  }

  {
    // a source which is a view, and a destination of another type of element
    std::array<int,4> numbers = {1, 2, 3, 4};
    std::array<long,4> destination = {};

    int result = inclusive_scan(transform(std::span(numbers), [](int x) { return 10 * x; }), std::span(destination), 1, std::plus{});

    assert(result == 101);
    assert((destination == std::array<long,4>{11, 31, 61, 101}));
  }

  {
    // a destination which keeps nothing: the result is still returned
    std::array<int,5> source = {1, 2, 3, 4, 5};

    int result = inclusive_scan(std::span(source), discard(5), 10, std::plus{});

    assert(result == 25);
  }

  {
    // a scan which continues in a second vector begins from the result of the first
    std::array<ns::affine,5> whole = {};
    ns::affine init{7,11};
    inclusive_scan(std::span(ns::functions), std::span(whole), init, ns::then{});

    std::array<ns::affine,5> parts = {};
    std::span first_source = std::span(ns::functions).first(2);
    std::span rest_of_source = std::span(ns::functions).subspan(2);

    ns::affine carry = inclusive_scan(first_source, std::span(parts).first(2), init, ns::then{});
    ns::affine result = inclusive_scan(rest_of_source, std::span(parts).subspan(2), carry, ns::then{});

    assert(parts == whole);
    assert(result == whole[4]);
  }

  {
    // the scan may be evaluated at compile time
    constexpr int result = []
    {
      std::array<int,4> numbers = {1, 2, 3, 4};
      return inclusive_scan(std::span(numbers), std::span(numbers), 5, std::plus{});
    }();

    static_assert(result == 15);
  }
}


void test_algorithms()
{
  test_inplace_inclusive_scan();
  test_inclusive_scan();
}
