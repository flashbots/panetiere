//! The vector commitment over the per-server leaf labels: a Merkle tree on
//! the HVC ring whose node hash is the Ring-SIS hash of the digits of the two
//! children, after Chipmunk. The hash is linear in the digits, so the paths
//! of several openings sum slot by slot to a path under the summed root.

use rayon::prelude::*;

use crate::hvc_stream::StreamingHvcDot;
use crate::rings::{HvcPoly, HVC_WIDTH};

/// Digit polynomials in one level of a path: the two children's.
const LEVEL: usize = 2 * HVC_WIDTH;

/// `h ∈ R_{q_hvc}^{2·HVC_WIDTH}`: the Ring-SIS hash of a node from the digits
/// of its two children.
#[derive(PartialEq, Eq)]
pub(crate) struct NodeHash {
    dot: StreamingHvcDot,
}

impl NodeHash {
    /// The hash with `h = h₀ ‖ h₁`: polynomial `d` of `h₀` multiplies digit
    /// `d` of the left child, and polynomial `d` of `h₁` digit `d` of the
    /// right child.
    pub(crate) fn new(h: &[HvcPoly; LEVEL]) -> Self {
        NodeHash {
            dot: StreamingHvcDot::new(h),
        }
    }

    /// `h^T · digits` over one level of a path: the digits of the left child,
    /// then of the right.
    pub(crate) fn hash(&self, digits: &[HvcPoly]) -> HvcPoly {
        debug_assert_eq!(digits.len(), LEVEL);
        self.dot.hash(digits)
    }

    /// Whether `path`, laid out as [`Tree::path`] gives it, leads from `leaf`
    /// at `index` up to `root`: the first level hashes to the root, every
    /// level below hashes to the child on the path above it, and the last
    /// level's child on the path is the leaf.
    pub(crate) fn walk(
        &self,
        root: &HvcPoly,
        path: &[HvcPoly],
        index: usize,
        leaf: &HvcPoly,
    ) -> bool {
        debug_assert_eq!(path.len() % LEVEL, 0);
        let depth = path.len() / LEVEL;
        if depth == 0 {
            return root == leaf;
        }
        let level = |i: usize| &path[i * LEVEL..(i + 1) * LEVEL];
        // the child of level `i` on the path, from its digits
        let on_path = |i: usize| {
            let (left, right) = level(i).split_at(HVC_WIDTH);
            let right_child = (index >> (depth - 1 - i)) & 1 == 1;
            HvcPoly::project(if right_child { right } else { left })
        };

        if self.hash(level(0)) != *root {
            return false;
        }
        for i in 1..depth {
            if self.hash(level(i)) != on_path(i - 1) {
                return false;
            }
        }
        on_path(depth - 1) == *leaf
    }
}

/// A Merkle tree over a power of two of leaf labels.
pub(crate) struct Tree {
    /// the digits of the nodes of each level below the root, the leaves
    /// first: node `j` of a level holds `j·HVC_WIDTH..(j+1)·HVC_WIDTH`
    digits: Vec<Vec<HvcPoly>>,
    root: HvcPoly,
}

impl Tree {
    /// The tree over `leaves`. Panics unless they are a power of two.
    pub(crate) fn build(leaves: Vec<HvcPoly>, hash: &NodeHash) -> Self {
        assert!(
            leaves.len().is_power_of_two(),
            "the number of leaves should be a power of two"
        );
        let mut digits = Vec::new();
        let mut nodes = leaves;
        while nodes.len() > 1 {
            let level: Vec<HvcPoly> = nodes
                .par_iter()
                .flat_map_iter(|node| node.decompose())
                .collect();
            nodes = level
                .par_chunks_exact(LEVEL)
                .map(|pair| hash.hash(pair))
                .collect();
            digits.push(level);
        }
        Tree {
            digits,
            root: nodes[0],
        }
    }

    /// The levels above the leaves: the length of a path.
    pub(crate) fn depth(&self) -> usize {
        self.digits.len()
    }

    /// The root, the commitment to the leaves.
    pub(crate) fn root(&self) -> HvcPoly {
        self.root
    }

    /// The path of leaf `index` as an opening stores it: for each level from
    /// the root down, the digits of the left child, then of the right, one of
    /// which is on the path. The last level's are the leaf and its sibling.
    pub(crate) fn path(&self, index: usize) -> Vec<HvcPoly> {
        let depth = self.depth();
        assert!(index < 1 << depth, "leaf {index} should be in the tree");
        let mut path = Vec::with_capacity(depth * LEVEL);
        for level in (0..depth).rev() {
            let left = (index >> level) & !1;
            path.extend_from_slice(&self.digits[level][left * HVC_WIDTH..(left + 2) * HVC_WIDTH]);
        }
        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    /// Every leaf's path walks up to the root, and not from another leaf or
    /// another position.
    #[test]
    fn paths_walk_from_their_leaf_to_the_root() {
        let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
        let hash = NodeHash::new(&core::array::from_fn(|_| HvcPoly::rand_poly(&mut rng)));
        for leaves in [2usize, 4, 8] {
            let labels: Vec<HvcPoly> = (0..leaves).map(|_| HvcPoly::rand_poly(&mut rng)).collect();
            let tree = Tree::build(labels.clone(), &hash);
            let depth = leaves.trailing_zeros() as usize;
            assert_eq!(tree.depth(), depth);
            for (index, label) in labels.iter().enumerate() {
                let path = tree.path(index);
                assert_eq!(path.len(), depth * LEVEL);
                let walks =
                    |index: usize, leaf: &HvcPoly| hash.walk(&tree.root(), &path, index, leaf);
                assert!(walks(index, label), "{leaves} leaves, leaf {index}");
                let other = (index + 1) % leaves;
                assert!(
                    !walks(index, &labels[other]),
                    "{leaves} leaves, leaf {index}: another leaf"
                );
                assert!(
                    !walks(other, label),
                    "{leaves} leaves, leaf {index}: another position"
                );
            }
        }
    }

    /// One leaf is its own root, with nothing to walk.
    #[test]
    fn one_leaf_is_the_root() {
        let mut rng = ChaCha20Rng::from_seed([8u8; 32]);
        let hash = NodeHash::new(&core::array::from_fn(|_| HvcPoly::rand_poly(&mut rng)));
        let label = HvcPoly::rand_poly(&mut rng);
        let tree = Tree::build(vec![label], &hash);
        assert_eq!(tree.depth(), 0);
        assert_eq!(tree.root(), label);
        assert!(tree.path(0).is_empty());
        assert!(hash.walk(&label, &[], 0, &label));
        assert!(!hash.walk(&label, &[], 0, &HvcPoly::default()));
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_three_leaves() {
        let mut rng = ChaCha20Rng::from_seed([9u8; 32]);
        let hash = NodeHash::new(&core::array::from_fn(|_| HvcPoly::rand_poly(&mut rng)));
        Tree::build(vec![HvcPoly::default(); 3], &hash);
    }
}
