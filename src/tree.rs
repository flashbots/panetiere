//! The vector commitment over the per-server leaf labels: a Merkle tree on
//! the HVC ring whose node hash is the Ring-SIS hash of the digits of the two
//! children, after Chipmunk. The hash is linear in the digits, so the paths
//! of several openings sum slot by slot to a path under the summed root.

use rand::Rng;
use rayon::prelude::*;

use crate::hvc_stream::StreamingHvcDot;
use crate::rings::{HvcPoly, HVC_WIDTH};

/// `h ∈ R_{q_hvc}^{2·HVC_WIDTH}`: the Ring-SIS hash of a node from the digits
/// of its two children.
pub(crate) struct NodeHash {
    dot: StreamingHvcDot,
}

impl NodeHash {
    pub(crate) fn init<R: Rng>(rng: &mut R) -> Self {
        NodeHash {
            dot: StreamingHvcDot::init(rng, 2 * HVC_WIDTH),
        }
    }

    /// `h^T · digits` over one level of a path: the digits of the left child,
    /// then of the right.
    pub(crate) fn hash(&self, digits: &[HvcPoly]) -> HvcPoly {
        debug_assert_eq!(digits.len(), 2 * HVC_WIDTH);
        self.dot.hash(digits)
    }

    fn hash_children(&self, left: &HvcPoly, right: &HvcPoly) -> HvcPoly {
        let mut digits = Vec::with_capacity(2 * HVC_WIDTH);
        digits.extend_from_slice(&left.decompose());
        digits.extend_from_slice(&right.decompose());
        self.hash(&digits)
    }
}

/// A Merkle tree over a power of two of leaf labels.
pub(crate) struct Tree {
    /// the nodes of each level, the leaves first and the root last
    levels: Vec<Vec<HvcPoly>>,
}

impl Tree {
    /// The tree over `leaves`. Panics unless they are a power of two.
    pub(crate) fn build(leaves: Vec<HvcPoly>, hash: &NodeHash) -> Self {
        assert!(
            leaves.len().is_power_of_two(),
            "a tree has a power of two of leaves"
        );
        let mut levels = vec![leaves];
        while levels.last().is_some_and(|level| level.len() > 1) {
            let above: Vec<HvcPoly> = levels[levels.len() - 1]
                .par_chunks_exact(2)
                .map(|pair| hash.hash_children(&pair[0], &pair[1]))
                .collect();
            levels.push(above);
        }
        Tree { levels }
    }

    /// The levels above the leaves: the length of a path.
    pub(crate) fn depth(&self) -> usize {
        self.levels.len() - 1
    }

    /// The root, the commitment to the leaves.
    pub(crate) fn root(&self) -> HvcPoly {
        self.levels[self.depth()][0]
    }

    /// The path of leaf `index` as an opening stores it: for each level from
    /// the root down, the digits of the left child, then of the right, one of
    /// which is on the path. The last level's are the leaf and its sibling.
    pub(crate) fn path(&self, index: usize) -> Vec<HvcPoly> {
        assert!(index < self.levels[0].len(), "leaf {index} is in the tree");
        let depth = self.depth();
        let mut path = Vec::with_capacity(depth * 2 * HVC_WIDTH);
        for level in (0..depth).rev() {
            let left = (index >> level) & !1;
            let nodes = &self.levels[level];
            path.extend_from_slice(&nodes[left].decompose());
            path.extend_from_slice(&nodes[left + 1].decompose());
        }
        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    /// Every path hashes up to the root, each level's on-path child being
    /// the node the level below hashes to, down to the leaf.
    #[test]
    fn paths_walk_from_the_leaf_to_the_root() {
        let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
        let hash = NodeHash::init(&mut rng);
        for leaves in [2usize, 4, 8] {
            let labels: Vec<HvcPoly> = (0..leaves).map(|_| HvcPoly::rand_poly(&mut rng)).collect();
            let tree = Tree::build(labels.clone(), &hash);
            let depth = leaves.trailing_zeros() as usize;
            assert_eq!(tree.depth(), depth);
            for (index, label) in labels.iter().enumerate() {
                let path = tree.path(index);
                assert_eq!(path.len(), depth * 2 * HVC_WIDTH);
                let level = |i: usize| &path[i * 2 * HVC_WIDTH..(i + 1) * 2 * HVC_WIDTH];
                let on_path = |i: usize| {
                    let (left, right) = level(i).split_at(HVC_WIDTH);
                    let right_child = (index >> (depth - 1 - i)) & 1 == 1;
                    HvcPoly::recompose(if right_child { right } else { left })
                };
                assert_eq!(
                    hash.hash(level(0)),
                    tree.root(),
                    "{leaves} leaves, leaf {index}"
                );
                for i in 1..depth {
                    assert_eq!(
                        hash.hash(level(i)),
                        on_path(i - 1),
                        "{leaves} leaves, leaf {index}"
                    );
                }
                assert_eq!(on_path(depth - 1), *label, "{leaves} leaves, leaf {index}");
            }
        }
    }

    /// One leaf is its own root, with nothing to walk.
    #[test]
    fn one_leaf_is_the_root() {
        let mut rng = ChaCha20Rng::from_seed([8u8; 32]);
        let hash = NodeHash::init(&mut rng);
        let label = HvcPoly::rand_poly(&mut rng);
        let tree = Tree::build(vec![label], &hash);
        assert_eq!(tree.depth(), 0);
        assert_eq!(tree.root(), label);
        assert!(tree.path(0).is_empty());
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_three_leaves() {
        let mut rng = ChaCha20Rng::from_seed([9u8; 32]);
        let hash = NodeHash::init(&mut rng);
        Tree::build(vec![HvcPoly::default(); 3], &hash);
    }
}
