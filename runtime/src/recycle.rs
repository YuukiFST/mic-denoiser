//! Global allocator that lets one thread reuse its freed blocks without entering the heap.
//!
//! tract allocates every intermediate tensor, about 370 blocks per frame. Every frame asks for the
//! same sizes, so after the first one the processing thread finds all of them in its own lists
//! and takes no heap lock. Other threads allocate from the system as usual.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;

/// Sizes are rounded up to this step, and each step has its own list.
const STEP: usize = 64;
const LARGEST: usize = 32 * 1024;
/// Blocks for tensors are over-aligned; the heap guarantees only `HEAP_ALIGN`.
const HEAP_ALIGN: usize = 16;
const TENSOR_ALIGN: usize = 64;

pub struct Recycler;

struct Lists {
    active: Cell<bool>,
    /// First free block of each alignment and size; a free block starts with the next one's
    /// address.
    free: [[Cell<*mut u8>; LARGEST / STEP]; 2],
}

thread_local! {
    static LISTS: Lists = const {
        Lists {
            active: Cell::new(false),
            free: [const { [const { Cell::new(ptr::null_mut()) }; LARGEST / STEP] }; 2],
        }
    };
}

/// Keeps the blocks this thread frees for its own later use, for as long as the process runs.
pub fn reuse_blocks_on_this_thread() {
    LISTS.with(|lists| lists.active.set(true));
}

/// The list for `layout` and the layout of every block in it.
///
/// All threads round alike, so a block may be freed on another thread than the one that made it.
fn class(layout: Layout) -> Option<([usize; 2], Layout)> {
    let tensor = layout.align() > HEAP_ALIGN;
    if layout.size() == 0 || layout.size() > LARGEST || layout.align() > TENSOR_ALIGN {
        return None;
    }
    let size = layout.size().next_multiple_of(STEP);
    let align = if tensor { TENSOR_ALIGN } else { HEAP_ALIGN };
    let block = Layout::from_size_align(size, align).ok()?;
    Some(([tensor as usize, size / STEP - 1], block))
}

// SAFETY: a block is in at most one list, and only between `dealloc` and the `alloc` that takes it
// out. `class` depends on the layout alone, so every block in a list has the size and alignment of
// that list, and `System` gets back each block with the layout it was made with. The thread-local
// needs no destructor and no allocation.
unsafe impl GlobalAlloc for Recycler {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(([tensor, size], block)) = class(layout) else {
            return unsafe { System.alloc(layout) };
        };
        LISTS.with(|lists| {
            let list = &lists.free[tensor][size];
            let first = list.get();
            if first.is_null() {
                return unsafe { System.alloc(block) };
            }
            list.set(unsafe { first.cast::<*mut u8>().read() });
            first
        })
    }

    unsafe fn dealloc(&self, address: *mut u8, layout: Layout) {
        let Some(([tensor, size], block)) = class(layout) else {
            return unsafe { System.dealloc(address, layout) };
        };
        LISTS.with(|lists| {
            if !lists.active.get() {
                return unsafe { System.dealloc(address, block) };
            }
            let list = &lists.free[tensor][size];
            unsafe { address.cast::<*mut u8>().write(list.get()) };
            list.set(address);
        });
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if class(layout).is_none() {
            return unsafe { System.alloc_zeroed(layout) };
        }
        let address = unsafe { self.alloc(layout) };
        if !address.is_null() {
            unsafe { address.write_bytes(0, layout.size()) };
        }
        address
    }

    unsafe fn realloc(&self, address: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller guarantees a valid size for this alignment.
        let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
        match (class(layout), class(new_layout)) {
            (None, None) => return unsafe { System.realloc(address, layout, new_size) },
            (Some((old, _)), Some((new, _))) if old == new => return address,
            _ => {}
        }
        unsafe {
            let moved = self.alloc(new_layout);
            if !moved.is_null() {
                ptr::copy_nonoverlapping(address, moved, layout.size().min(new_size));
                self.dealloc(address, layout);
            }
            moved
        }
    }
}
