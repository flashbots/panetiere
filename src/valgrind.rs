//! Valgrind client requests for the constant-time tests. Memcheck treats memory
//! marked secret as undefined, and reports every conditional jump and every
//! memory address that depends on it. Outside Valgrind, the requests do
//! nothing, and cost a few instructions; code that declares a value public
//! calls one, so they are compiled in.

#[cfg(test)]
const MAKE_MEM_UNDEFINED: usize = 0x4D43_0001;
const MAKE_MEM_DEFINED: usize = 0x4D43_0002;

/// Valgrind's client request: an instruction sequence without effect, which
/// Valgrind recognizes.
#[cfg(target_arch = "x86_64")]
fn client_request(args: [usize; 6]) {
    // SAFETY: the rotations of rdi add up to 128 bits, and the xchg exchanges
    // rbx with itself.
    unsafe {
        core::arch::asm!(
            "rol rdi, 3",
            "rol rdi, 13",
            "rol rdi, 61",
            "rol rdi, 51",
            "xchg rbx, rbx",
            inout("rdx") 0usize => _,
            in("rax") args.as_ptr(),
        );
    }
}

#[cfg(target_arch = "aarch64")]
fn client_request(args: [usize; 6]) {
    // SAFETY: the rotations of x12 add up to 128 bits, and the orr leaves x10
    // unchanged.
    unsafe {
        core::arch::asm!(
            "ror x12, x12, #3",
            "ror x12, x12, #13",
            "ror x12, x12, #51",
            "ror x12, x12, #61",
            "orr x10, x10, x10",
            inout("x3") 0usize => _,
            in("x4") args.as_ptr(),
        );
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn client_request(_args: [usize; 6]) {}

fn mark<T: ?Sized>(request: usize, x: &T) {
    let addr = x as *const T as *const u8 as usize;
    client_request([request, addr, core::mem::size_of_val(x), 0, 0, 0]);
}

/// Marks `x` as secret.
#[cfg(test)]
pub(crate) fn secret<T: ?Sized>(x: &T) {
    mark(MAKE_MEM_UNDEFINED, x);
}

/// Marks `x` as public, e.g. an output that may depend on secrets.
pub(crate) fn public<T: ?Sized>(x: &T) {
    mark(MAKE_MEM_DEFINED, x);
}
