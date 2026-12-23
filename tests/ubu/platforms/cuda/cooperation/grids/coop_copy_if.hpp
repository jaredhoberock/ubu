#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

// mixes the bits of x
constexpr std::uint32_t mix(std::uint32_t x)
{
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x;
}

// the part of an element of a source which the test's predicate is asked of:
// the element itself, or the second part of an element which is a pair
template<class T>
constexpr T value_of(T x)
{
  return x;
}

template<class P, class T>
constexpr T value_of(std::pair<P,T> x)
{
  return x.second;
}

// a grid of num_blocks blocks copies the elements x of n elements for which x % 3 < num_kept_of_3
// into a destination with room for the given number of elements
//
// the grid's source is source_of(input), where input is a span of the n elements
// the grid's destination is destination_of(output), where output is a span of the elements with room
// grainsize is either nothing, for coop_copy_if's default, or a constant
//
// this checks the elements copied, the elements after the destination, and the two sizes each thread receives
template<class T, ubu::integral_like B, class F, class D, class... G>
void test_coop_copy_if(int n, int room, int num_kept_of_3, B block_size, int num_blocks, F source_of, D destination_of, G... grainsize)
{
#if defined(__CUDACC__)
  using namespace ubu;

  // the elements are less than 1000, and a few positions hold the same element
  device_vector<T> input(n);
  for(int i = 0; i < n; ++i)
  {
    input[i] = T(mix(i / 2) % 1000);
  }

  // the destination is followed by guards which no thread may store to
  // a guard is not an element
  T guard = 1000;
  int num_guards = 64;
  device_vector<T> result(room + num_guards, guard);

  // each thread records the two sizes it receives
  // they begin at a value no right answer has
  int num_threads = block_size * num_blocks;
  device_vector<std::size_t> num_read(num_threads, n + 1);
  device_vector<std::size_t> num_copied(num_threads, n + 1);

  std::span input_view(input.data(), input.size());
  std::span result_view(result.data(), room);
  std::span num_read_view(num_read.data(), num_read.size());
  std::span num_copied_view(num_copied.data(), num_copied.size());

  auto source = source_of(input_view);
  auto destination = destination_of(result_view);

  auto pred = [=](const auto& x)
  {
    return int(value_of(x) % 3) < num_kept_of_3;
  };

  std::pair shape(block_size, num_blocks);

  // each block's workspace and the grid's have the bytes coop_copy_if takes
  std::pair workspace_shape = cuda::dynamic_size_in_bytes_of_coop_copy_if<T>(n, block_size, grainsize...);

  cuda::coop_executor gpu;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(gpu);

  cuda::event after = bulk_execute_with_workspace_after(gpu, alloc, before, shape, workspace_shape, [=](ubu::int2 coord, auto workspace)
  {
    basic_cooperator grid(coord, shape, workspace);

    std::pair sizes = cuda::coop_copy_if(grid, source, destination, pred, grainsize...);

    auto [block, block_idx] = subgroup_and_id(grid);
    int i = block_idx * block_size + id(block);

    num_read_view[i] = sizes.first;
    num_copied_view[i] = sizes.second;
  });

  wait(after);

  // the expected result is std::copy_if of the source, read on the host, into a destination which can fill
  // the host's destination is of the same kind as the grid's
  int source_size = ubu::shape(source);
  std::vector<T> expected(room + num_guards, guard);
  auto expected_destination = destination_of(std::span(expected.data(), room));
  std::size_t expected_num_read = source_size;
  std::size_t expected_num_copied = 0;
  for(int i = 0; i < source_size; ++i)
  {
    if(pred(source[i]))
    {
      if(expected_num_copied == std::size_t(room))
      {
        expected_num_read = i;
        break;
      }

      expected_destination[expected_num_copied++] = source[i];
    }
  }

  bool succeeded = std::equal(expected.begin(), expected.end(), result.begin());

  for(int i = 0; i < num_threads; ++i)
  {
    succeeded = succeeded and num_read[i] == expected_num_read and num_copied[i] == expected_num_copied;
  }

  if(not succeeded)
  {
    std::cerr << "test_coop_copy_if<" << sizeof(T) << " bytes>(" << n << ", " << room << ", " << num_kept_of_3 << ", " << int(block_size) << ", " << num_blocks << ", ...) failed" << std::endl;
    assert(false);
  }
#endif
}

// the number of elements of test_coop_copy_if's input which are kept
constexpr int num_kept(int n, int num_kept_of_3)
{
  int result = 0;
  for(int i = 0; i < n; ++i)
  {
    result += int(mix(i / 2) % 1000 % 3) < num_kept_of_3;
  }

  return result;
}

// the grainsize of coop_copy_if when it is given none, and when it is given one
template<class T>
constexpr int grainsize_of()
{
  return ubu::cuda::default_coop_copy_if_grainsize_v<T>;
}

template<class T, int N>
constexpr int grainsize_of(ubu::constant<N>)
{
  return N;
}

// tests sizes around the multiples of a tile, with destinations which have room for everything kept and for less
template<class T, ubu::integral_like B, class F, class D, class... G>
void test_coop_copy_if(B block_size, int num_blocks, F source_of, D destination_of, G... grainsize)
{
  int tile_size = grainsize_of<T>(grainsize...) * block_size;

  for(int n : {0, 1, 31, 33, tile_size - 1, tile_size, tile_size + 1, 3 * tile_size - 5, 7 * tile_size + 13, 20 * tile_size})
  {
    // no element is kept, a third of the elements are kept, and every element is kept
    for(int num_kept_of_3 : {0, 1, 3})
    {
      int kept = num_kept(n, num_kept_of_3);

      // room for every element, for exactly the elements kept, for one fewer, for half of them, and for none
      for(int room : {n, kept, std::max(0, kept - 1), kept / 2, 0})
      {
        test_coop_copy_if<T>(n, room, num_kept_of_3, block_size, num_blocks, source_of, destination_of, grainsize...);
      }
    }
  }
}

void test_coop_copy_if()
{
  using namespace ubu;

  auto span = [](auto input)
  {
    return input;
  };

  // a view of the input's elements which is not a span of memory
  auto view = [](auto input)
  {
    return transform(input, std::identity());
  };

  // the input in two parts, one after the other
  // the elements copied must be the input's, not their positions
  auto two_parts = [](auto input)
  {
    int half = input.size() / 2;
    return concat(trim(input, half), drop(input, half));
  };

  // a view which changes the elements, so the predicate is asked of the changed elements
  // a changed element is odd, so none is a guard
  auto changed = [](auto input)
  {
    return transform(input, [](auto x)
    {
      return 2 * x + 1;
    });
  };

  // windows shorter than the input
  auto first_half = [](auto input)
  {
    return trim(input, input.size() / 2);
  };

  auto middle_half = [](auto input)
  {
    return crop(input, input.size() / 4, input.size() / 2);
  };

  // a view in which nothing is hidden
  auto nothing_hidden = [](auto input)
  {
    return hide(input, false);
  };

  // each element with its position, as a pair
  auto with_positions = [](auto input)
  {
    return transform(enumerate(input), [](auto position_and_element)
    {
      auto [position, element] = position_and_element;
      return std::pair<int,int>(position, element);
    });
  };

  // a destination which keeps nothing
  auto nothing_kept = [](auto output)
  {
    return discard(output.size());
  };

  // a destination whose element takes a pair, keeps the pair's second part, and discards the first
  auto without_positions = [](auto output)
  {
    return zip(discard(output.size()), output);
  };

  for(int num_blocks : {1, 2, 7})
  {
    // the default grainsize
    test_coop_copy_if<int>(64_c, num_blocks, span, span);
    test_coop_copy_if<std::uint64_t>(64_c, num_blocks, span, span);

    // an odd grainsize, an even grainsize, and a single element for each thread
    test_coop_copy_if<int>(128_c, num_blocks, span, span, 5_c);
    test_coop_copy_if<std::uint64_t>(64_c, num_blocks, span, span, 4_c);
    test_coop_copy_if<int>(64_c, num_blocks, span, span, 1_c);

    // a source which is not a span of memory
    test_coop_copy_if<int>(64_c, num_blocks, view, span, 5_c);

    // sources which are not the input's span, each of whose elements exist
    test_coop_copy_if<int>(64_c, num_blocks, two_parts, span, 5_c);
    test_coop_copy_if<int>(64_c, num_blocks, changed, span, 5_c);
    test_coop_copy_if<int>(64_c, num_blocks, first_half, span, 5_c);
    test_coop_copy_if<int>(64_c, num_blocks, middle_half, span, 5_c);
    test_coop_copy_if<int>(64_c, num_blocks, nothing_hidden, span, 5_c);

    // destinations which are not a span of memory: the output in two parts, and one which keeps nothing
    test_coop_copy_if<int>(64_c, num_blocks, span, two_parts, 5_c);
    test_coop_copy_if<int>(64_c, num_blocks, span, nothing_kept, 5_c);

    // neither the source nor the destination is a span of memory, and their elements are of different types
    test_coop_copy_if<int>(64_c, num_blocks, with_positions, without_positions, 5_c);
  }
}
