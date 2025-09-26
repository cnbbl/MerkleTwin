// Copyright (c) Facebook, Inc. and its affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! This module provides definitions of the tree node and the paddable sparse Merkle tree,
//! together with methods of tree generation/update, Merkle proof generation, and random sampling.
#![allow(dead_code)]

use std::cell::RefCell;
use std::fmt::Debug;
use std::rc::Rc;

use crate::{
    error::{DecodingError, TreeError},
    index::{TreeIndex, MAX_HEIGHT},
    pad_secret::{Secret, ALL_ZEROS_SECRET},
    traits::{Mergeable, Paddable, ProofExtractable, Serializable},
    utils::tree_index_from_u64,
    utils::{log_2, Nil},
};

/// The direction of a child node, either left or right.
#[derive(Debug, Clone, PartialEq, Copy)]
pub enum ChildDir {
    Left,
    Right,
}

/// The type of a tree node:
/// an internal node has child nodes;
/// a padding node has padding value and no child node;
/// a leaf node has real value and no child node.
#[derive(Debug, Clone, PartialEq)]
pub enum NodeType {
    /// An internal node has child nodes.
    Internal,
    /// A padding node has padding value and no child node.
    Padding,
    /// A leaf node has real value and no child node.
    Leaf,
}

impl Default for NodeType {
    /// The default NodeType is [NodeType::Internal](../tree/enum.NodeType.html#variant.Internal)
    fn default() -> NodeType {
        NodeType::Internal
    }
}

impl<P, V> Mergeable for (P, V)
where
    P: Mergeable + Clone,
    V: Mergeable + Clone,
{
    fn merge(left: &(P, V), right: &(P, V)) -> (P, V) {
        let merged_0 = P::merge(&left.0, &right.0);
        let merged_1 = V::merge(&left.1, &right.1);
        (merged_0, merged_1)
    }
    fn verify_merge(lch: &(P, V), rch: &(P, V)) -> bool {
        P::verify_merge(&lch.0, &rch.0) && V::verify_merge(&lch.1, &rch.1)
    }
}

/// A node in the SMT, consisting of the links to its parent, child nodes, value and node type.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TreeNode<V1, V2> {
    // The reference to its parent/left child/right child.
    // Being ```None``` for non-existing node.
    parent: Option<Rc<RefCell<TreeNode<V1, V2>>>>,
    lch: Option<Rc<RefCell<TreeNode<V1, V2>>>>,
    rch: Option<Rc<RefCell<TreeNode<V1, V2>>>>,

    value: (V1, V2),
    // The value of the tree node.
    node_type: NodeType, // The type of the node.
}

impl<V1: Clone + Default + Mergeable + Paddable, V2: Clone + Default + Mergeable + Paddable>
    TreeNode<V1, V2>
{
    /// The constructor.
    pub fn new(node_type: NodeType) -> TreeNode<V1, V2> {
        TreeNode {
            parent: None,
            lch: None,
            rch: None,
            value: (V1::default(), V2::default()),
            node_type,
        }
    }

    /// Returns the reference to the left child of the tree node.
    ///
    /// If the child node doesn't exist, return ```None```.
    pub fn get_lch(&self) -> Option<Rc<RefCell<TreeNode<V1, V2>>>> {
        self.lch.clone()
    }

    /// Returns the reference to the right child of the tree node.
    ///
    /// If the child node doesn't exist, return ```None```.
    pub fn get_rch(&self) -> Option<Rc<RefCell<TreeNode<V1, V2>>>> {
        self.rch.clone()
    }

    /// Returns the reference to the child in the input direction of the tree node.
    ///
    /// If the child node doesn't exist, return ```None```.
    pub fn get_child_by_dir(&self, dir: ChildDir) -> Option<Rc<RefCell<TreeNode<V1, V2>>>> {
        match dir {
            ChildDir::Left => self.lch.clone(),
            ChildDir::Right => self.rch.clone(),
        }
    }

    /// Returns the reference to the parent of the tree node.
    ///
    /// If the parent node doesn't exist, return ```None```.
    pub fn get_parent(&self) -> Option<Rc<RefCell<TreeNode<V1, V2>>>> {
        self.parent.clone()
    }

    /// Returns the node type.
    pub fn get_node_type(&self) -> &NodeType {
        &self.node_type
    }

    /// Returns the value of the tree node.
    pub fn get_value(&self) -> (V1, V2) {
        self.value.clone()
    }

    /// Set the reference to the parent node as the input.
    pub fn set_parent(&mut self, idx: Rc<RefCell<TreeNode<V1, V2>>>) {
        self.parent = Some(idx);
    }

    /// Set the reference to the left child as the input.
    pub fn set_lch(&mut self, idx: Rc<RefCell<TreeNode<V1, V2>>>) {
        self.lch = Some(idx);
    }

    /// Set the reference to the right child as the input.
    pub fn set_rch(&mut self, idx: Rc<RefCell<TreeNode<V1, V2>>>) {
        self.rch = Some(idx);
    }

    /// Set the value of the tree node as the input.
    pub fn set_value(&mut self, val: (V1, V2)) {
        self.value = val;
    }

    /// Set the tree node type as the input.
    pub fn set_node_type(&mut self, x: NodeType) {
        self.node_type = x;
    }
}

/// Paddable sparse Merkle tree.
#[derive(Default, Debug, Clone)]
pub struct SparseMerkleTree<P, V> {
    height: usize,
    // The height of the SMT.
    root: Rc<RefCell<TreeNode<P, V>>>,
    // The reference to the root of the SMT.
    num_nodes: usize,
}

impl<
        P: Clone + Default + Mergeable + Paddable + ProofExtractable,
        V: Clone + Default + Mergeable + Paddable + ProofExtractable,
    > SparseMerkleTree<P, V>
where
    <P as ProofExtractable>::ProofNode: Clone + Default + Eq + Mergeable + Serializable,
{
    /// The constructor.
    ///
    /// Panics if the input height exceeds [MAX_HEIGHT](../index/constant.MAX_HEIGHT.html).
    pub fn new(height: usize) -> SparseMerkleTree<P, V> {
        if height > MAX_HEIGHT {
            panic!("{}", DecodingError::ExceedMaxHeight);
        }
        let mut root_node = TreeNode::<P, V>::new(NodeType::Padding);
        root_node.set_value((
            P::padding(&TreeIndex::zero(0), &ALL_ZEROS_SECRET),
            V::padding(&TreeIndex::zero(0), &ALL_ZEROS_SECRET),
        ));
        SparseMerkleTree {
            height,
            root: Rc::new(RefCell::new(root_node)),
            num_nodes: 1,
        }
    }

    /// A simple Merkle tree constructor, where all items are added next to each other from left to
    /// right. Note that zero padding secret is used and the height depends on the input list size.
    /// Use this helper constructor only when simulating a plain Merkle tree.
    pub fn new_merkle_tree(list: &[(P, V)]) -> SparseMerkleTree<P, V> {
        if list.len() < 1 {
            return SparseMerkleTree::new(1);
        }
        let height = log_2(list.len());
        let mut smtree = Self::new(height);
        smtree.build_merkle_tree_zero_padding(list);
        smtree
    }

    pub fn set_root_node(&mut self, root: Rc<RefCell<TreeNode<P, V>>>) {
        self.root = root;
    }

    pub fn set_nodes_num(&mut self, num: usize) {
        self.num_nodes = num;
    }

    /// Returns the height of the SMT.
    pub fn get_height(&self) -> usize {
        self.height
    }

    /// Returns the number of nodes in the SMT.
    pub fn get_nodes_num(&self) -> usize {
        self.num_nodes
    }

    /// Returns the tree node by references.
    ///
    /// Panics if the reference is out of range.
    pub fn get_node_proof_by_refs(
        &self,
        list: &[Rc<RefCell<TreeNode<P, V>>>],
    ) -> Vec<(P::ProofNode, V::ProofNode)> {
        let mut vec = Vec::new();
        for link in list {
            vec.push((
                link.borrow().get_value().0.get_proof_node(),
                link.borrow().get_value().1.get_proof_node(),
            ));
        }
        vec
    }

    /// Returns the reference to the root ndoe.
    pub fn get_root_ref(&self) -> Rc<RefCell<TreeNode<P, V>>> {
        self.root.clone()
    }

    /// Returns the raw data of the root.
    pub fn get_root_raw(&self) -> (P, V) {
        self.root.borrow().get_value()
    }

    /// Returns the data of the root that is visible in the Merkle proof.
    pub fn get_root(&self) -> (P::ProofNode, V::ProofNode) {
        (
            self.get_root_raw().0.get_proof_node(),
            self.get_root_raw().1.get_proof_node(),
        )
    }

    pub fn get_leaf(&self, index: &TreeIndex) -> Option<(P::ProofNode, V::ProofNode)> {
        match self.get_leaf_by_index(index) {
            None => None,
            Some(x) => Some((
                x.borrow().value.0.get_proof_node(),
                x.borrow().value.1.get_proof_node(),
            )),
        }
    }

    pub fn get_leaf_raw(&self, index: &TreeIndex) -> Option<(P, V)> {
        match self.get_leaf_by_index(index) {
            None => None,
            Some(x) => Some((x.borrow().value.0.clone(), x.borrow().value.1.clone())),
        }
    }

    // Returns the ref and tree index of the ancestor that is closest to the input index in the tree.
    // Panics if the height of the input index doesn't match with that of the tree.
    // 根据输入的树索引，找到节点。
    pub fn get_closest_ancestor_ref_index(
        &self,
        idx: &TreeIndex,
    ) -> (Rc<RefCell<TreeNode<P, V>>>, TreeIndex) {
        // Panics if the the height of the input index doesn't match with the tree height.
        if idx.get_height() != self.height {
            panic!("{}", TreeError::HeightNotMatch);
        }

        let mut ancestor = self.get_root_ref();
        let mut ancestor_idx = *idx;
        // Navigate by the tree index from the root node to the queried node.
        for i in 0..self.height {
            if idx.get_bit(i) == 0 {
                // The queried index is in the left sub-tree.
                if ancestor.borrow().get_lch().is_none() {
                    // Terminates at current bit if there is no child node to follow along.
                    ancestor_idx = ancestor_idx.get_prefix(i);
                    break;
                }
                let tmp = ancestor.borrow().get_lch().unwrap().clone();
                ancestor = tmp;
            } else {
                // The queried index is in the right sub-tree.
                if ancestor.borrow().get_rch().is_none() {
                    // Terminates at current bit if there is no child node to follow along.
                    ancestor_idx = ancestor_idx.get_prefix(i);
                    break;
                }
                let tmp = ancestor.borrow().get_rch().unwrap().clone();
                ancestor = tmp;
            }
        }
        (ancestor, ancestor_idx)
    }

    /// Returns the tree node of a queried tree index.
    ///
    /// Panics if the the height of the input index doesn't match with the tree height.
    ///
    /// If the node doesn't exist, return ```None```.
    pub fn get_leaf_by_index(&self, idx: &TreeIndex) -> Option<Rc<RefCell<TreeNode<P, V>>>> {
        let (node, node_idx) = self.get_closest_ancestor_ref_index(idx);
        if node_idx.get_height() < self.height {
            None
        } else {
            Some(node)
        }
    }

    /// Returns the index-ref-child triples of all tree nodes in a BFS order.
    pub fn get_index_ref_child_triples(
        &self,
    ) -> Vec<(TreeIndex, Rc<RefCell<TreeNode<P, V>>>, usize, usize)> {
        // Run a BFS (right child first and then left child) to go through all tree nodes and
        // generate the tree index for each node in the meanwhile.
        // The first node in the vector is the root.
        let mut vec = vec![(TreeIndex::zero(0), self.get_root_ref(), 0, 0)];
        let mut head: usize = 0;
        while head < vec.len() {
            // If there is a right child, add it to the vector.
            let rch = vec[head].1.borrow().get_rch().clone();
            // If there is a left child, add it to the vector.
            let lch = vec[head].1.borrow().get_lch().clone();
            if let Some(x) = lch {
                vec.push((vec[head].0.get_lch_index(), x.clone(), 0, 0));
                vec[head].2 = vec.len() - 1;
            }
            if let Some(x) = rch {
                vec.push((vec[head].0.get_rch_index(), x.clone(), 0, 0));
                vec[head].3 = vec.len() - 1;
            }
            // Move on to the next node in the vector.
            head += 1;
        }
        vec
    }

    // Returns the index-node pairs of the input node type.
    fn get_nodes_of_type(
        &self,
        _node_type: NodeType,
    ) -> Vec<(TreeIndex, Rc<RefCell<TreeNode<P, V>>>)> {
        let mut vec: Vec<(TreeIndex, Rc<RefCell<TreeNode<P, V>>>)> = Vec::new();
        let nodes = self.get_index_ref_child_triples();
        for (key, value, _, _) in nodes.iter() {
            if _node_type == *value.borrow().get_node_type() {
                vec.push((*key, value.clone()));
            }
        }
        vec
    }

    /// Returns the index-node pairs of all leaf nodes.
    pub fn get_leaves(&self) -> Vec<(TreeIndex, Rc<RefCell<TreeNode<P, V>>>)> {
        self.get_nodes_of_type(NodeType::Leaf)
    }

    /// Returns the index-node pairs of all padding nodes.
    pub fn get_paddings(&self) -> Vec<(TreeIndex, Rc<RefCell<TreeNode<P, V>>>)> {
        self.get_nodes_of_type(NodeType::Padding)
    }

    /// Returns the index-node pairs of all internal nodes.
    pub fn get_internals(&self) -> Vec<(TreeIndex, Rc<RefCell<TreeNode<P, V>>>)> {
        self.get_nodes_of_type(NodeType::Internal)
    }

    /// Add a new child to the input parent node.
    fn add_child(&mut self, parent: Rc<RefCell<TreeNode<P, V>>>, dir: ChildDir) {
        let node: TreeNode<P, V> = TreeNode::new(NodeType::Internal);
        let node_link = Rc::new(RefCell::new(node));
        self.num_nodes += 1;

        // Link the child to the parent node.
        match dir {
            ChildDir::Left => {
                parent.borrow_mut().set_lch(node_link.clone());
            }
            ChildDir::Right => {
                parent.borrow_mut().set_rch(node_link.clone());
            }
        }
        node_link.borrow_mut().set_parent(parent); // Link the parent to the child node.
    }

    /// Add a left child to the input parent node.
    fn add_lch(&mut self, parent: Rc<RefCell<TreeNode<P, V>>>) {
        self.add_child(parent, ChildDir::Left);
    }

    /// Add a right child to the input parent node.
    fn add_rch(&mut self, parent: Rc<RefCell<TreeNode<P, V>>>) {
        self.add_child(parent, ChildDir::Right);
    }

    /// Add a new node in the node list with the input node type and value,
    /// and return the reference to the new node.
    fn add_node(&mut self, node_type: NodeType) -> Rc<RefCell<TreeNode<P, V>>> {
        let node_link = Rc::new(RefCell::new(TreeNode::new(node_type)));
        self.num_nodes += 1;
        node_link
    }

    /// Set references to child nodes and the value as the merging result of two child nodes.
    pub fn set_children(
        parent: Rc<RefCell<TreeNode<P, V>>>,
        lref: Rc<RefCell<TreeNode<P, V>>>,
        rref: Rc<RefCell<TreeNode<P, V>>>,
    ) {
        parent.borrow_mut().set_lch(lref.clone());
        parent.borrow_mut().set_rch(rref.clone());

        let lch = lref.borrow().get_value();
        let rch = rref.borrow().get_value();
        let value = Mergeable::merge(&lch, &rch); // 使用 H, V进行调用
        parent.borrow_mut().set_value(value);
    }

    /// Check if the tree indexes in the list are all valid and sorted.
    ///
    /// If the height of some index doesn't match with the height of the tree,
    /// return [TreeError::HeightNotMatch](../error/enum.TreeError.html#variant.HeightNotMatch).
    ///
    /// If the indexes are not in order,
    /// return [TreeError::IndexNotSorted](../error/enum.TreeError.html#variant.IndexNotSorted).
    ///
    /// If there are duplicated indexes in the list,
    /// return [TreeError::IndexDuplicated](../error/enum.TreeError.html#variant.IndexDuplicated).
    pub fn check_index_list_validity(&self, list: &[(TreeIndex, (P, V))]) -> Option<TreeError> {
        // Check validity of the input list.
        for (i, item) in list.iter().enumerate() {
            // Panic if any index in the list doesn't match with the height of the SMT.
            if item.0.get_height() != self.height {
                return Some(TreeError::HeightNotMatch);
            }
            // Panic if two consecutive indexes after sorting are the same.
            if i > 0 {
                if item.0 < list[i - 1].0 {
                    return Some(TreeError::IndexNotSorted);
                }
                if item.0 == list[i - 1].0 {
                    return Some(TreeError::IndexDuplicated);
                }
            }
        }
        None
    }

    /// Construct SMT from the input list of sorted index-value pairs, index being the sorting key.
    ///
    /// If the height of some index in the input list doesn't match with the height of the tree,
    /// return [TreeError::HeightNotMatch](../error/enum.TreeError.html#variant.HeightNotMatch).
    ///
    /// If the indexes in the input list are not in order,
    /// return [TreeError::IndexNotSorted](../error/enum.TreeError.html#variant.IndexNotSorted).
    ///
    /// If there are duplicated indexes in the list,
    /// return [TreeError::IndexDuplicated](../error/enum.TreeError.html#variant.IndexDuplicated).
    // 创建tree的底层代码，需要加入value?
    pub fn construct_smt_nodes(
        &mut self,
        list: &[(TreeIndex, (P, V))],
        secret: &Secret,
    ) -> Option<TreeError> {
        // Check the validity of the input list.
        if let Some(x) = self.check_index_list_validity(list) {
            return Some(x);
        }

        // If the input list is empty, no change to the tree.
        if list.is_empty() {
            return None;
        }

        self.num_nodes = 0;

        let mut layer: Vec<(TreeIndex, Rc<RefCell<TreeNode<P, V>>>)> = Vec::new();
        for item in list.iter() {
            let node_link = self.add_node(NodeType::Leaf);
            self.root = node_link.clone(); // The root is the last node added to the tree.
            node_link
                .borrow_mut()
                .set_value((item.1 .0.clone(), item.1 .1.clone()));
            layer.push((item.0, node_link));
        }

        // Build the tree layer by layer.
        for _ in (0..self.height).rev() {
            let mut upper: Vec<(TreeIndex, Rc<RefCell<TreeNode<P, V>>>)> = Vec::new(); // The upper layer to be constructed.

            // Build the upper layer starting from the left-most tree index of the current highest existing layer.
            let mut head = 0;
            let length = layer.len();
            while head < length {
                // Get the index and instance of the current child node.
                let node_idx = &layer[head].0;
                let node_link = layer[head].1.clone(); // Reference to the current node.

                // Get the index and instance of the parent node,
                // which is to be added to the upper layer.
                let parent_idx = node_idx.get_parent_index();
                let parent = self.add_node(NodeType::Internal); //如何set_value?
                self.root = parent.clone(); // The root is the last node added to the tree.

                // Get the index and instance of the sibling node,
                // which is to be merged with the current node to get the value of the current node.
                let sibling_idx = node_idx.get_sibling_index();
                let sibling_link: Rc<RefCell<TreeNode<P, V>>>; // Reference to the sibling node.
                if node_idx.get_last_bit() == 0 {
                    // When the current node is the left child of its parent,
                    // its sibling either is the next node in the sorted list,
                    // or doesn't exist yet.
                    if head < length - 1 && layer[head + 1].0 == sibling_idx {
                        // When the sibling is the next node in the list,
                        // retrieve the node reference, and move the pointer to the next node.
                        sibling_link = layer[head + 1].1.clone();
                        head += 1; // Move the pointer to the next node.
                    } else {
                        // When the sibling doesn't exist, generate a new padding node.
                        sibling_link = self.add_node(NodeType::Padding);
                        sibling_link.borrow_mut().set_value((
                            Paddable::padding(&sibling_idx, secret),
                            Paddable::padding(&sibling_idx, secret), //vector commitment应该如何进行初始化？ 如何知道是哪个padding?
                        ));
                        //Internode 可以仿照这个设置value
                    }
                    SparseMerkleTree::<P, V>::set_children(
                        parent.clone(),
                        node_link.clone(),
                        sibling_link.clone(),
                    );
                } else {
                    // When the current node is the right node of its parent,
                    // its sibling doesn't exist yet, so need to generate a new padding node.
                    sibling_link = self.add_node(NodeType::Padding);
                    sibling_link.borrow_mut().set_value((
                        Paddable::padding(&sibling_idx, secret),
                        Paddable::padding(&sibling_idx, secret),
                    ));
                    SparseMerkleTree::<P, V>::set_children(
                        parent.clone(),
                        sibling_link.clone(),
                        node_link.clone(),
                    );
                }

                node_link.borrow_mut().set_parent(parent.clone());
                sibling_link.borrow_mut().set_parent(parent.clone());
                upper.push((parent_idx, parent)); // Add the new parent node to the upper layer for generating the next layer.

                head += 1; // Done with the current node, move the pointer to the next node.
            }
            layer.clear();
            layer = upper; // Continue to generate the upper layer.
        }
        None
    }

    /// Build SMT from the input list of sorted index-value pairs, index being the sorting key.
    ///
    /// Panics if the input list is not valid.
    pub fn build(&mut self, list: &[(TreeIndex, (P, V))], secret: &Secret) {
        if let Some(x) = self.construct_smt_nodes(list, secret) {
            panic!("{}", x);
        }
    }

    /// Build simple Merkle tree from the input list with zero padding secret.
    ///
    /// Panics if the input list is not valid.
    fn build_merkle_tree_zero_padding(&mut self, list: &[(P, V)]) {
        let tree_list: Vec<(TreeIndex, (P, V))> = list
            .iter()
            .enumerate()
            .map(|(index, p)| (tree_index_from_u64(self.height, index as u64), p.clone()))
            .collect();
        if let Some(x) = self.construct_smt_nodes(&tree_list, &ALL_ZEROS_SECRET) {
            panic!("{}", x);
        }
    }

    /// Retrieve the path from the root to the input leaf node.
    /// If there is any node on the path or its sibling not existing yet, add it to the tree.
    fn retrieve_path(&mut self, key: &TreeIndex) -> Vec<Rc<RefCell<TreeNode<P, V>>>> {
        let mut vec = Vec::new();

        // Start from the index of the root.
        let mut node_idx = TreeIndex::zero(0);
        let mut node = self.get_root_ref();
        vec.push(node.clone()); // Add the root to the path.

        for i in 0..self.height {
            // Add the left child if not exist.
            if node.borrow().get_lch().is_none() {
                self.add_lch(node.clone());
            }
            // Add the right child if not exist.
            if node.borrow().get_rch().is_none() {
                self.add_rch(node.clone());
            }

            // Move on to the next node in the path.
            if key.get_bit(i) == 0 {
                // Go to the left child.
                let tmp = node.borrow().get_lch().unwrap();
                node = tmp;
                node_idx = node_idx.get_lch_index();
            } else {
                // Go to the right child.
                let tmp = node.borrow().get_rch().unwrap();
                node = tmp;
                node_idx = node_idx.get_rch_index();
            }
            vec.push(node.clone());
        }
        vec
    }

    /// Update the tree by modifying the leaf node of a certain tree index.
    ///
    /// Panics if the height of the input index doesn't match with that of the tree.
    pub fn update(&mut self, key: &TreeIndex, value: (P, V), secret: &Secret) {
        // Panic if the height of the input tree index doesn't match with that of the tree.
        if key.get_height() != self.height {
            panic!("{}", TreeError::HeightNotMatch)
        }

        let vec = self.retrieve_path(key); // Retrieve the path from the root to the input leaf node.

        // Update the leaf node.
        let len = vec.len();
        vec[len - 1].borrow_mut().set_node_type(NodeType::Leaf);
        vec[len - 1].borrow_mut().set_value(value);

        assert_eq!(len - 1, self.height); // Make sure the length of the path matches with the tree height.

        // Merge nodes to update parent nodes along the path from the leaf to the root.
        let mut idx = *key; // The node index starting from the leaf node.
        for i in (0..len - 1).rev() {
            let parent = vec[i].clone(); // The link to the parent node.
            parent.borrow_mut().set_node_type(NodeType::Internal);

            // Get the link to and the index of the sibling node.
            let sibling = if idx.get_last_bit() == 0 {
                parent.borrow().get_rch().unwrap()
            } else {
                parent.borrow().get_lch().unwrap()
            };
            let sibling_idx: TreeIndex = idx.get_sibling_index();

            // Adjust the node type of the sibling node.
            let tmp = sibling.borrow().clone();
            match *tmp.get_node_type() {
                NodeType::Leaf => (),
                _ => {
                    // If the sibling node has no child, it is a padding node.
                    if tmp.get_lch().is_none() && tmp.get_rch().is_none() {
                        sibling.borrow_mut().set_node_type(NodeType::Padding);
                        sibling.borrow_mut().set_value((
                            Paddable::padding(&sibling_idx, secret),
                            Paddable::padding(&sibling_idx, secret),
                        ));
                    }
                }
            }

            // Merge the two child nodes and set the value of the parent node.
            let new_value = Mergeable::merge(
                &parent.borrow().get_lch().unwrap().borrow().get_value(),
                &parent.borrow().get_rch().unwrap().borrow().get_value(),
            );
            parent.borrow_mut().set_value(new_value);

            idx = idx.get_parent_index(); // Move on to the node at the upper layer.
        }
    }

    /// Returns the references to the input leaf node and siblings of nodes long the Merkle path from the root to the leaf.
    /// The result is a list of references ```[leaf, sibling, ..., sibling]```.
    ///
    /// If the input leaf node doesn't exist, return ```None```.
    ///
    /// Panics if the height of the input index is different from the height of the tree.
    pub fn get_merkle_path_ref(&self, idx: &TreeIndex) -> Option<Vec<Rc<RefCell<TreeNode<P, V>>>>> {
        // Panics if the height of the input index is different from the height of the tree.
        if idx.get_height() != self.height {
            panic!("{}", TreeError::HeightNotMatch);
        }

        let mut siblings = Vec::new();
        let mut node = self.get_root_ref();
        // Add references to sibling nodes along the path from the root to the input node.
        for i in 0..self.height {
            if idx.get_bit(i) == 0 {
                // Add the reference to the right child to the sibling list and move on to the left child.
                node.borrow().get_lch()?;
                siblings.push(node.borrow().get_rch().unwrap());
                let tmp = node.borrow().get_lch().unwrap();
                node = tmp;
            } else {
                // Add the reference to the left child to the sibling list and move on to the right child.
                node.borrow().get_rch()?;
                siblings.push(node.borrow().get_lch().unwrap());
                let tmp = node.borrow().get_rch().unwrap();
                node = tmp;
            }
        }
        let mut path = vec![node];
        path.append(&mut siblings);
        Some(path) // Some([leaf, sibling, ..., sibling])
    }

    /// Returns the references to the input leaves and siblings of nodes long the batched Merkle paths from the root to the leaves.
    /// The result is a list of references ```[leaf, ..., leaf, sibling, ..., sibling]```.
    ///
    /// If the root or some input leaf node doesn't exist, return ```None```.
    ///
    /// If the input list is empty, return an empty vector.
    ///
    /// Panics if the input list is not valid.
    pub fn get_merkle_path_ref_batch(
        &self,
        list: &[TreeIndex],
    ) -> Option<Vec<Rc<RefCell<TreeNode<P, V>>>>> {
        // If the input list is empty, return an empty vector.
        if list.is_empty() {
            return Some(Vec::new());
        }

        // Construct an SMT from the input list of indexes with void value.
        // Panics if the input list is invalid for constructing an SMT.
        let mut proof_tree: SparseMerkleTree<Nil, Nil> = SparseMerkleTree::new(self.height);
        let mut list_for_building: Vec<(TreeIndex, (Nil, Nil))> = Vec::new();
        for index in list {
            list_for_building.push((*index, (Nil, Nil)));
        }
        if let Some(x) = proof_tree.construct_smt_nodes(&list_for_building, &ALL_ZEROS_SECRET) {
            panic!("{}", x);
        }

        // Extract values of leaves and siblings in the batched Merkle proof from the original SMT
        // in the BFS order of all nodes in proof_tree.
        let mut leaves: Vec<Rc<RefCell<TreeNode<P, V>>>> = Vec::new();
        let mut siblings: Vec<Rc<RefCell<TreeNode<P, V>>>> = Vec::new();
        let vec = proof_tree.get_index_ref_child_triples(); // Get the index-ref pair in BFS order.
        let mut smt_refs = vec![]; // Map from nodes in proof_tree to nodes in self.
        smt_refs.push(self.get_root_ref());
        for (i, (_idx, proof_ref, _, _)) in vec.iter().enumerate() {
            let smt_ref = smt_refs[i].clone();
            match proof_ref.borrow().node_type {
                // The padding node in proof_tree is a sibling node in the batched proof.
                NodeType::Padding => {
                    siblings.push(smt_ref.clone());
                }
                // The leaf node in proof_tree in also a leaf node in the batched proof.
                NodeType::Leaf => {
                    leaves.push(smt_ref.clone());
                }
                NodeType::Internal => {}
            }
            // Map the left child of current node in proof_tree to that of the referenced node in the original SMT.
            if let Some(_) = proof_ref.borrow().get_lch() {
                smt_ref.borrow().get_lch()?;
                smt_refs.push(smt_ref.borrow().get_lch().unwrap());
            }
            // Map the right child of current node in proof_tree to that of the referenced node in the original SMT.
            if let Some(_) = proof_ref.borrow().get_rch() {
                smt_ref.borrow().get_rch()?;
                smt_refs.push(smt_ref.borrow().get_rch().unwrap());
            }
        }
        leaves.append(&mut siblings);
        Some(leaves) // Some([leaf, ..., leaf, sibling, ..., sibling])
    }

    /// Returns the tree index of closest left/right (depending on input direction) node in the tree.
    pub fn get_closest_index_by_dir(
        &self,
        ancestor_ref: Rc<RefCell<TreeNode<P, V>>>,
        ancestor_idx: TreeIndex,
        dir: ChildDir,
    ) -> Option<TreeIndex> {
        let mut closest_ref = ancestor_ref;
        let mut closest_idx = ancestor_idx;
        // Find the node of which the subtree contains the closest node.
        while !Rc::ptr_eq(&closest_ref, &self.get_root_ref()) {
            let parent_ref = closest_ref.borrow().get_parent().unwrap();
            let tmp = parent_ref.borrow().get_child_by_dir(dir);
            if tmp.is_none() {
                // When the parent node doesn't have a non-padding dir child or the current node itself is the left child,
                // go up to the upper level.
                closest_ref = parent_ref;
                closest_idx = closest_idx.get_prefix(closest_idx.get_height() - 1);
            } else {
                let tmp = tmp.unwrap();
                if Rc::ptr_eq(&closest_ref, &tmp)
                    || *tmp.borrow().get_node_type() == NodeType::Padding
                {
                    // When the parent node doesn't have a non-padding dir child or the current node itself is the left child,
                    // go up to the upper level.
                    closest_ref = parent_ref;
                    closest_idx = closest_idx.get_prefix(closest_idx.get_height() - 1);
                } else {
                    // The sibling of the current node is a dir-child of its parent, thus its subtree contains the target node.
                    closest_ref = parent_ref.borrow().get_child_by_dir(dir).unwrap();
                    closest_idx = closest_idx.get_sibling_index();
                    break;
                }
            }
        }

        if closest_idx.get_height() == 0 {
            // The closest left/right node doesn't exist in the tree.
            return None;
        }
        let mut opp_dir = ChildDir::Left;
        if dir == ChildDir::Left {
            opp_dir = ChildDir::Right;
        }

        // Retrieve the opp_dir most node in the subtree, which is our target.
        while *closest_ref.borrow().get_node_type() == NodeType::Internal {
            if *closest_ref
                .borrow()
                .get_child_by_dir(opp_dir)
                .unwrap()
                .borrow()
                .get_node_type()
                == NodeType::Padding
            {
                let tmp = closest_ref.borrow().get_child_by_dir(dir).unwrap();
                closest_ref = tmp;
                closest_idx = closest_idx.get_child_index_by_dir(dir);
            } else {
                let tmp = closest_ref.borrow().get_child_by_dir(opp_dir).unwrap();
                closest_ref = tmp;
                closest_idx = closest_idx.get_child_index_by_dir(opp_dir);
            }
        }
        Some(closest_idx)
    }

    /// Returns the index-reference pairs to necessary padding nodes to prove that
    /// the input index is the left/right (depending on the input direction) most real leaf in the tree.
    /// Note that the reference is the offset from the end of the sibling list.
    pub fn get_padding_proof_by_dir_index_ref_pairs(
        idx: &TreeIndex,
        dir: ChildDir,
    ) -> Vec<(TreeIndex, usize)> {
        let mut opp_dir = ChildDir::Right;
        let mut dir_bit = 0;
        if dir == ChildDir::Right {
            opp_dir = ChildDir::Left;
            dir_bit = 1;
        }

        // Along the path from the leaf node to the root,
        // any sibling that is an opp_dir child of its parent,
        // it must be a padding node and should be part of proof.
        let mut refs: Vec<(TreeIndex, usize)> = Vec::new();
        for i in (0..idx.get_height()).rev() {
            if idx.get_bit(i) == dir_bit {
                refs.push((
                    idx.get_prefix(i).get_child_index_by_dir(opp_dir),
                    idx.get_height() - 1 - i,
                ));
            }
        }
        refs
    }

    /// Returns the index-reference pairs to necessary padding nodes to prove that
    /// there are no other real leaf nodes between the input indexes in the tree.
    /// Note that the reference is the offset from the end of the sibling list.
    ///
    /// Panics if the input indexes don't have the same height or not in the right order.
    pub fn get_padding_proof_batch_index_ref_pairs(
        left_idx: &TreeIndex,
        right_idx: &TreeIndex,
    ) -> Vec<(TreeIndex, usize)> {
        // Panics if the heights of two indexes don't match.
        if left_idx.get_height() != right_idx.get_height() {
            panic!("{}", TreeError::HeightNotMatch);
        }
        // Panics if the two indexes are not in the right order.
        if left_idx >= right_idx {
            panic!("{}", TreeError::IndexNotSorted);
        }

        // Check all siblings in the batched Merkle proof of the two input indexes.
        // If any sibling or the subtree of the sibling is between the two input indexes,
        // they must be padding nodes and should be included in the padding node proof.
        let mut refs: Vec<(TreeIndex, usize)> = Vec::new();
        let mut cur_ref = 0usize;
        let mut index: [TreeIndex; 2] = [*left_idx, *right_idx];
        let mut parent: [TreeIndex; 2] =
            [left_idx.get_parent_index(), right_idx.get_parent_index()];
        while parent[0] != parent[1] {
            // There won't be such padding nodes in above the common ancestor of two input indexes.
            for dir_bit in (0..2).rev() {
                if index[dir_bit].get_last_bit() == dir_bit as u8 {
                    // If the current index or the subtree of the index is between the two input indexes,
                    // add it to the reference of padding node proof.
                    // Not that the reference is the offset from the end of the sibling list in the Merkle proof.
                    refs.push((index[dir_bit].get_sibling_index(), cur_ref));
                }
                index[dir_bit] = parent[dir_bit];
                parent[dir_bit] = parent[dir_bit].get_parent_index();
                cur_ref += 1;
            }
        }
        refs
    }
}
