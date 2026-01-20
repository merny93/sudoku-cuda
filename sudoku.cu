#include <iostream>
#include <math.h>
#include <assert.h>

#define PUZZLE_SIZE 81
#define MAX_ITERS 20
#define ALL_VALUES 0b111111111
#define STACK_DEPTH 100

#define cell_t uint16_t

enum PruneStatus
{
    PRUNE_SOLVED,
    PRUNE_UNSOLVABLE,
    PRUNE_UNDETERMINED
};

__device__ __forceinline__ bool is_single(cell_t bits)
{
    return bits && !(bits & (bits - 1));
}

/* Helper function to compute the constraints for one specific contraint group

Check if the value is already set in stone (one candidate) and if so mark it as used
if not then check if the candidates in this cell are unique in this constraint group
This is done by starting with the unique bit mask as all possibilities and then removing any candidates that have been seen more than once in the constraint group.
The seen_once bit mask is ored with all the candidates so if seen_once and val are set then that makes that not unique and it is removed from the unique bit mask.

*/

__device__ __forceinline__ void constrain_group(cell_t val, cell_t *used, cell_t *unique, cell_t *seen_once)
{
    if (is_single(val))
    {
        // if already set in stone then mark as used
        *used |= val;
    }

    // unique must be unqiue and if already seen it must not be in the current cell
    *unique = *unique & (~((*seen_once) & val));
    // keep track of what has been seen at least once
    *seen_once |= val;
}

__device__ __forceinline__ PruneStatus prune(cell_t *grid)
{
    int idx = threadIdx.x;

    // instantiate memory for constraints
    // _used is the bit maks of already used values in the constraint group
    // _unique is the bit mask of values that only have one possibility in the constraint group and therefore must be used in the one cell that has that possibility

    __shared__ cell_t row_used[9];
    __shared__ cell_t row_unique[9];
    __shared__ cell_t col_used[9];
    __shared__ cell_t col_unique[9];
    __shared__ cell_t box_used[9];
    __shared__ cell_t box_unique[9];
    __shared__ bool changed;
    __shared__ bool unsolvable;
    __shared__ bool solved;

    for (int iter = 0; iter < MAX_ITERS; iter++)
    {
        // unclear if this synchronization is necessary
        // best make sure everyone is done the last iteration before resetting the shared variables for the next iteration
        __syncthreads();
        if (idx == 42) // that thread isnt doing any work so it can be used to track if any changes were made or if the puzzle is unsolvable
        {
            changed = false;
            unsolvable = false;
            solved = true;
        }

        // it seems like computing the constraints first is less work

        if (idx < 9)
        {
            cell_t seen_once = 0;
            int contraint_group_n = idx;
            row_used[contraint_group_n] = 0;
            row_unique[contraint_group_n] = ALL_VALUES;
#pragma unroll
            for (int i = contraint_group_n * 9; i < (contraint_group_n + 1) * 9; i++)
            {
                constrain_group(grid[i], &row_used[contraint_group_n], &row_unique[contraint_group_n], &seen_once);
            }
            // row constraints
        }
        else if (idx < 18)
        {
            // column constraints
            int contraint_group_n = idx - 9;
            cell_t seen_once = 0;
            col_used[contraint_group_n] = 0;
            col_unique[contraint_group_n] = ALL_VALUES;
#pragma unroll
            for (int i = contraint_group_n; i < PUZZLE_SIZE; i += 9)
            {
                constrain_group(grid[i], &col_used[contraint_group_n], &col_unique[contraint_group_n], &seen_once);
            }
        }
        else if (idx < 27)
        {
            cell_t seen_once = 0;
            int contraint_group_n = idx - 18;
            box_used[contraint_group_n] = 0;
            box_unique[contraint_group_n] = ALL_VALUES;
            int box_row_start = (contraint_group_n / 3) * 3;
            int box_col_start = (contraint_group_n % 3) * 3;
#pragma unroll
            for (int i = 0; i < 3; i++)
            {
#pragma unroll
                for (int j = 0; j < 3; j++)
                {
                    int cell_idx = (box_row_start + i) * 9 + (box_col_start + j);
                    constrain_group(grid[cell_idx], &box_used[contraint_group_n], &box_unique[contraint_group_n], &seen_once);
                }
            }
        }
        __syncthreads();

        cell_t val = grid[idx];
        cell_t prev_val = val;
        if (!is_single(val))
        {
            // now that all contraints are computed they may be applied to the cells in parallel
            int row = idx / 9;
            int col = idx % 9;
            int box = (row / 3) * 3 + (col / 3);
            cell_t used = row_used[row] | col_used[col] | box_used[box];
            cell_t unique = row_unique[row] | col_unique[col] | box_unique[box];

            val &= ~used; // remove used values from possibilities

            // check against unique values in the constraint groups and if there is a unique possibility that is not already used then set the cell to that value
            if (is_single(unique & val))
            {
                val &= unique;
            }
            grid[idx] = val;
        }
        // if anything changed its changed
        if (prev_val != val)
        {
            changed = true;
        }
        // if anything is zero then the puzzle is unsolvable
        if (val == 0)
        {
            unsolvable = true;
        }
        // if all are single values then the puzzle is solved
        if (!is_single(val))
        {
            solved = false;
        }

        // wait for everyone to finish updating the grid before moving on
        __syncthreads();

        if (unsolvable)
        {
            return PRUNE_UNSOLVABLE; // no solution possible
        }
        if (solved)
        {
            return PRUNE_SOLVED; // puzzle solved
        }
        if (!changed)
        {
            return PRUNE_UNDETERMINED; // no more changes can be made with simple pruning
        }
    }
    // this should not be reached because the number of iterations is limited to MAX_ITERS. throw an error
    int NOT_ENOUGH_ITERS_IN_PRUNE = 0;
    assert(NOT_ENOUGH_ITERS_IN_PRUNE);
    return PRUNE_UNDETERMINED;
}

/* Counts numbers of bits set in the cell_t, there are better bit twidle hacks maybe? but this isnt too bad... */
__device__ __forceinline__ int count_candidates(cell_t val)
{
    int count = 0;
#pragma unroll
    for (int i = 0; i < 9; i++)
    {
        if (val & (1 << i))
        {
            count++;
        }
    }
    return count;
}

/* This is effectivly an argmin reduction. The problem is im not doing it smart lel */
__device__ __forceinline__ int find_min_candidates(cell_t *grid)
{
    int idx = threadIdx.x;
    int min_count = 10; // more than the max possible candidates
    __shared__ int counts[PUZZLE_SIZE];
    __shared__ int min_idx;
    counts[idx] = count_candidates(grid[idx]);
    __syncthreads();

    if (idx == 0)
    {
        for (int i = 0; i < PUZZLE_SIZE; i++)
        {
            if (counts[i] > 1 && counts[i] < min_count)
            {
                min_count = counts[i];
                min_idx = i;
                if (min_count == 2)
                {
                    break; // cant do better than 2 candidates so stop searching
                }
            }
        }
    }
    __syncthreads();
    return min_idx;
}


__global__ void solve_sudoku(cell_t *grid)
{
    int idx = threadIdx.x;
    // copy to shared memory for fast access
    __shared__ cell_t grid_stack[STACK_DEPTH][PUZZLE_SIZE];
    __shared__ int guess_stack[STACK_DEPTH][2]; // [][0] is the index of the cell being guessed and [][1] is the bit mask being guessed
    __shared__ int stack_ptr;
    if (idx == 0)
    {
        stack_ptr = 0;
    }

    grid_stack[0][idx] = grid[idx];

    while (true)
    {
        __syncthreads();
        enum PruneStatus status = prune(grid_stack[stack_ptr]);
        __syncthreads();
        if (status == PRUNE_SOLVED)
        {
            // base case just return the solution
            grid[idx] = grid_stack[stack_ptr][idx];
            __syncthreads();
            return;
        }
        else if (status == PRUNE_UNSOLVABLE)
        {
            // backtrack
            __shared__ int next_guess_idx;
            __shared__ cell_t next_guess_bits;
            // only thread 0 does the backtracking logic
            if (idx == 0)
            {
                while (stack_ptr > 0)
                {
                    // discard the unsolvable grid
                    stack_ptr--;
                    // stack ptr is decrcemented before the access to guess_stack since it lags by one
                    int last_idx = guess_stack[stack_ptr][0];
                    cell_t last_mask = (cell_t)guess_stack[stack_ptr][1];
                    // the while loop only runs if stack_ptr is 1 or more so this is safe
                    cell_t possible_values = grid_stack[stack_ptr][last_idx];

                    bool found_next = false;
                    // find the next possible guess, its the next MSB set after last_val
                    for (next_guess_bits = last_mask << 1; next_guess_bits <= 1 << (9 - 1); next_guess_bits <<= 1)
                    {
                        if (possible_values & next_guess_bits)
                        {
                            found_next = true;
                            break;
                        }
                    }
                    if (found_next)
                    {
                        // increment the ptr, copy the grid with the new guess in it
                        stack_ptr++;
                        next_guess_idx = last_idx;
                        // guess stack entry lags grid stack by one
                        guess_stack[stack_ptr - 1][0] = next_guess_idx;
                        guess_stack[stack_ptr - 1][1] = next_guess_bits;
                        break;
                    }
                    else
                    {
                        // no more guesses at this level, backtrack further
                        continue;
                    }
                }
            }
            __syncthreads();
            // broke out of the loop cause we either found a new guess or stack_ptr is 0
            if (stack_ptr == 0)
            {
                // no solution found
                return;
            }
            // apply the new guess and copy the grid
            if (idx == next_guess_idx)
            {
                grid_stack[stack_ptr][idx] = next_guess_bits;
            }
            else
            {
                grid_stack[stack_ptr][idx] = grid_stack[stack_ptr - 1][idx];
            }
            __syncthreads();
        }
        else if (status == PRUNE_UNDETERMINED)
        {
            // need to make a guess
            int min_idx = find_min_candidates(grid_stack[stack_ptr]);
            if (idx == 0)
            {
                stack_ptr++;
            }
            if (stack_ptr >= STACK_DEPTH - 1)
            {
                // stack overflow
                int STACK_OVERFLOW_IN_SOLVE_SUDOKU = 0;
                assert(STACK_OVERFLOW_IN_SOLVE_SUDOKU);
                return;
            }
            __syncthreads();
            if (idx == min_idx)
            {
                cell_t possible_values = grid_stack[stack_ptr - 1][min_idx];
                // find the first possible value
                cell_t guess_bits;
                for (guess_bits = 1; guess_bits <= 1 << (9 - 1); guess_bits <<= 1)
                {
                    if (possible_values & guess_bits)
                    {
                        break;
                    }
                }
                grid_stack[stack_ptr][idx] = guess_bits;
                // guess stack entry lags grid stack by one since there is an initial grid with no guess
                guess_stack[stack_ptr - 1][0] = min_idx;
                guess_stack[stack_ptr - 1][1] = guess_bits;
            }
            else
            {
                grid_stack[stack_ptr][idx] = grid_stack[stack_ptr - 1][idx];
            }
        }
    }
}
void parse_puzzle(int n, char *puzzle, cell_t *grid)
{
    for (int i = 0; i < n; i++)
    {
        if (puzzle[i] == '0')
        {
            grid[i] = 0b111111111; // all possibilities
        }
        else
        {
            int val = puzzle[i] - '0';
            grid[i] = 1 << (val - 1); // set only the bit corresponding to the value
        }
    }
}

void introspect_grid(int n, cell_t *grid)
{
    for (int i = 0; i < n; i++)
    {
        std::cout << grid[i] << " ";
    }
    std::cout << std::endl;
}

void pretty_print(int n, cell_t *grid)
{
    for (int i = 0; i < n; i++)
    {
        if (grid[i] == 0)
        {
            // no possibilities
            std::cout << "x ";
        }
        else
        {
            // check if more than one possibility
            bool seen = false;
            bool multiple = false;
            int value = 0;
            for (int j = 0; j < 9; j++)
            {
                if (grid[i] & (1 << j))
                {
                    if (seen)
                    {
                        std::cout << ". ";
                        multiple = true;
                        break;
                    }
                    seen = true;
                    value = j + 1;
                }
            }
            if (!multiple)
            {
                std::cout << value << " ";
            }
        }
        if ((i + 1) % 3 == 0)
            std::cout << " ";
        if ((i + 1) % 9 == 0)
            std::cout << std::endl;
        if ((i + 1) % 27 == 0)
            std::cout << std::endl;
    }
}

int main(void)
{

    // char puzzle[] = "003020600900305001001806400008102900700000008006708200002609500800203009005010300";
    char puzzle[] = "850002400720000009004000000000107002305000900040000000000080070017000000000036040";
    cell_t *grid_h = (cell_t *)malloc(PUZZLE_SIZE * sizeof(cell_t));
    parse_puzzle(PUZZLE_SIZE, puzzle, grid_h);

    cell_t *grid_d;
    cudaMalloc(&grid_d, PUZZLE_SIZE * sizeof(cell_t));
    cudaMemcpy(grid_d, grid_h, PUZZLE_SIZE * sizeof(cell_t), cudaMemcpyHostToDevice);

    solve_sudoku<<<1, PUZZLE_SIZE>>>(grid_d); // runs in under 100us...
    

    cudaMemcpy(grid_h, grid_d, PUZZLE_SIZE * sizeof(cell_t), cudaMemcpyDeviceToHost);
    pretty_print(PUZZLE_SIZE, grid_h);

    free(grid_h);
    cudaFree(grid_d);

    return 0;
}