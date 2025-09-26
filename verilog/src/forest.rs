use std::cell::RefCell;
use std::cmp::Ordering;
use std::fmt::Debug;
use std::marker::PhantomData;
use std::rc::Rc;

use crate::utils::cmp_vector;
use acc_rsa::hash::{hash_to_vec, GeneralHasher};
use smtree::error::DecodingError;
use smtree::{
    index::TreeIndex,
    traits::{Mergeable, Paddable, ProofExtractable, Serializable},
    tree::{NodeType, SparseMerkleTree, TreeNode},
    utils::{bytes_to_usize, log_2, usize_to_bytes},
};

use crate::traits::VectorCommitmentForVerilog;
use crate::verilog_node::{HashVectorTreeNode, MerkleLeafNode, NodePayload};

#[derive(Clone, Debug)]
pub struct ForestAppendProof<D, V>
where
    D: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
{
    hashes: Vec<Vec<u8>>,
    vcs: Vec<<V as VectorCommitmentForVerilog>::Commitment>,
    phantom: PhantomData<D>,
}

impl<D, V> ForestAppendProof<D, V>
where
    D: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
{
    pub fn new() -> Self {
        Self {
            hashes: vec![],
            vcs: vec![],
            phantom: PhantomData,
        }
    }

    pub fn add(&mut self, hash: Vec<u8>, vc: <V as VectorCommitmentForVerilog>::Commitment) {
        self.hashes.push(hash);
        self.vcs.push(vc);
    }

    pub fn get_hashes(&self) -> &Vec<Vec<u8>> {
        &self.hashes
    }
    pub fn get_vcs(&self) -> &Vec<<V as VectorCommitmentForVerilog>::Commitment> {
        &self.vcs
    }
}

impl<D, V> PartialEq for ForestAppendProof<D, V>
where
    D: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
    V::Commitment: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        if self.hashes.len() != other.hashes.len() || self.vcs.len() != other.vcs.len() {
            return false;
        }
        for i in 0..self.hashes.len() {
            if cmp_vector(&self.hashes[i], &other.hashes[i]) != Ordering::Equal {
                return false;
            }
        }
        for i in 0..self.vcs.len() {
            if self.vcs[i] != other.vcs[i] {
                return false;
            }
        }
        true
    }
}

impl<D, V> Eq for ForestAppendProof<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    V::Commitment: Eq,
{
}

impl<D, V> Serializable for ForestAppendProof<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    V::Commitment: Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        // 写长度
        out.extend_from_slice(&usize_to_bytes(
            self.hashes.len(),
            (usize::BITS / 8) as usize,
        ));
        // 写 hashes
        for h in &self.hashes {
            debug_assert_eq!(h.len(), D::OUTPUT_SIZE);
            out.extend_from_slice(h);
        }
        // 写 vcs
        for c in &self.vcs {
            out.extend_from_slice(&c.serialize());
        }
        out
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError> {
        let sz = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        // 读 hashes
        if bytes.len() - *begin < D::OUTPUT_SIZE * sz {
            return Err(DecodingError::BytesNotEnough);
        }
        let mut hashes = Vec::with_capacity(sz);
        for _ in 0..sz {
            let mut h = vec![0u8; D::OUTPUT_SIZE];
            h.copy_from_slice(&bytes[*begin..*begin + D::OUTPUT_SIZE]);
            *begin += D::OUTPUT_SIZE;
            hashes.push(h);
        }
        // 读 vcs
        let mut vcs = Vec::with_capacity(sz);
        for _ in 0..sz {
            let c = V::Commitment::deserialize_as_a_unit(bytes, begin)?;
            vcs.push(c);
        }
        Ok(Self {
            hashes,
            vcs,
            phantom: PhantomData,
        })
    }
}

// =============== Index Proof ===============
#[derive(Clone, Debug)]
pub struct ForestIndexProof<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    hashes: Vec<Vec<u8>>,
    vcs: Vec<V::Commitment>,
    phantom: PhantomData<D>,
}

impl<D, V> ForestIndexProof<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    pub fn new() -> Self {
        Self {
            hashes: vec![],
            vcs: vec![],
            phantom: PhantomData,
        }
    }

    pub fn add(&mut self, hash: Vec<u8>, vc: V::Commitment) {
        self.hashes.push(hash);
        self.vcs.push(vc);
    }

    pub fn get_hashes(&self) -> &Vec<Vec<u8>> {
        &self.hashes
    }
    pub fn get_vcs(&self) -> &Vec<V::Commitment> {
        &self.vcs
    }
}

impl<D, V> PartialEq for ForestIndexProof<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    V::Commitment: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        if self.hashes.len() != other.hashes.len() || self.vcs.len() != other.vcs.len() {
            return false;
        }
        for i in 0..self.hashes.len() {
            if cmp_vector(&self.hashes[i], &other.hashes[i]) != Ordering::Equal {
                return false;
            }
        }
        for i in 0..self.vcs.len() {
            if self.vcs[i] != other.vcs[i] {
                return false;
            }
        }
        true
    }
}
impl<D, V> Eq for ForestIndexProof<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    V::Commitment: Eq,
{
}

impl<D, V> Serializable for ForestIndexProof<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    V::Commitment: Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&usize_to_bytes(
            self.hashes.len(),
            (usize::BITS / 8) as usize,
        ));
        for h in &self.hashes {
            debug_assert_eq!(h.len(), D::OUTPUT_SIZE);
            out.extend_from_slice(h);
        }
        for c in &self.vcs {
            out.extend_from_slice(&c.serialize());
        }
        out
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError> {
        let sz = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        if bytes.len() - *begin < D::OUTPUT_SIZE * sz {
            return Err(DecodingError::BytesNotEnough);
        }
        let mut hashes = Vec::with_capacity(sz);
        for _ in 0..sz {
            let mut h = vec![0u8; D::OUTPUT_SIZE];
            h.copy_from_slice(&bytes[*begin..*begin + D::OUTPUT_SIZE]);
            *begin += D::OUTPUT_SIZE;
            hashes.push(h);
        }
        let mut vcs = Vec::with_capacity(sz);
        for _ in 0..sz {
            let c = V::Commitment::deserialize_as_a_unit(bytes, begin)?;
            vcs.push(c);
        }
        Ok(Self {
            hashes,
            vcs,
            phantom: PhantomData,
        })
    }
}

// =============== ForestIndex ===============
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ForestIndex {
    tree_id: usize,
    leaf_id: usize,
}
impl Default for ForestIndex {
    fn default() -> Self {
        Self {
            tree_id: 0,
            leaf_id: 0,
        }
    }
}
impl ForestIndex {
    pub fn new(tree_id: usize, leaf_id: usize) -> Self {
        Self { tree_id, leaf_id }
    }
    pub fn get_tree_id(&self) -> usize {
        self.tree_id
    }
    pub fn get_leaf_id(&self) -> usize {
        self.leaf_id
    }
}
impl Serializable for ForestIndex {
    fn serialize(&self) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&usize_to_bytes(self.tree_id, (usize::BITS / 8) as usize));
        v.extend_from_slice(&usize_to_bytes(self.leaf_id, (usize::BITS / 8) as usize));
        v
    }
    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError> {
        let tree_id = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        let leaf_id = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        Ok(Self { tree_id, leaf_id })
    }
}

// =============== ForestDigest：带 vc ===============
#[derive(Clone, Debug)]
pub struct ForestDigest<D, V>
where
    D: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
{
    size: usize,
    hash: Vec<u8>,
    vc: V::Commitment,
    phantom: PhantomData<D>,
}
impl<D, V> PartialEq for ForestDigest<D, V>
where
    D: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
    V::Commitment: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.size == other.size
            && cmp_vector(&self.hash, &other.hash) == Ordering::Equal
            && self.vc == other.vc
    }
}
impl<D, V> Eq for ForestDigest<D, V>
where
    D: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
    V::Commitment: Eq,
{
}
impl<D, V> ForestDigest<D, V>
where
    D: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
{
    pub fn new(size: usize, hash: Vec<u8>, vc: V::Commitment) -> Self {
        Self {
            size,
            hash,
            vc,
            phantom: PhantomData,
        }
    }
    pub fn get_size(&self) -> usize {
        self.size
    }
    pub fn get_hash(&self) -> &Vec<u8> {
        &self.hash
    }
    pub fn get_vc(&self) -> &V::Commitment {
        &self.vc
    }
}
impl<D, V> Serializable for ForestDigest<D, V>
where
    D: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
    V::Commitment: Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&usize_to_bytes(self.size, (usize::BITS / 8) as usize));
        out.extend_from_slice(&self.hash);
        out.extend_from_slice(&self.vc.serialize());
        out
    }
    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError> {
        let size = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        if bytes.len() - *begin < D::OUTPUT_SIZE {
            return Err(DecodingError::BytesNotEnough);
        }
        let mut hash = vec![0u8; D::OUTPUT_SIZE];
        hash.copy_from_slice(&bytes[*begin..*begin + D::OUTPUT_SIZE]);
        *begin += D::OUTPUT_SIZE;
        let vc = V::Commitment::deserialize_as_a_unit(bytes, begin)?;
        Ok(Self {
            size,
            hash,
            vc,
            phantom: PhantomData,
        })
    }
}

// =============== Forest 主体：同时维护 hashes 和 vcs 的“前缀栈” ===============
#[derive(Clone, Debug)]
pub struct MTForest<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    n: usize,
    trees: Vec<SparseMerkleTree<NodePayload<D, V, MerkleLeafNode<D, V>>>>,
    hashes: Vec<Vec<u8>>,
    vcs: Vec<V::Commitment>, // 与 hashes 对齐的“前缀聚合”
}

impl<D, V> Default for MTForest<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn default() -> Self {
        Self {
            n: 0,
            trees: vec![SparseMerkleTree::<NodePayload<D, V, MerkleLeafNode<D, V>>>::new(0)],
            hashes: vec![vec![0; D::OUTPUT_SIZE]],
            vcs: vec![V::new_empty()],
        }
    }
}

impl<D, V> MTForest<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    V::Commitment: Clone,
{
    pub fn get_n(&self) -> usize {
        self.n
    }
    pub fn get_tree_num(&self) -> usize {
        self.trees.len() - 1
    }

    pub fn get_digest(&self) -> ForestDigest<D, V> {
        ForestDigest::new(
            self.n,
            self.hashes.last().unwrap().clone(),
            self.vcs.last().unwrap().clone(),
        )
    }
}

impl<D, V> PartialEq for MTForest<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    V::Commitment: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.hashes == other.hashes && self.vcs == other.vcs
    }
}

impl<D, V> MTForest<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    V::Commitment: PartialEq,
    HashVectorTreeNode<D, V>: Clone + Default + Mergeable + Paddable + ProofExtractable,
    <HashVectorTreeNode<D, V> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable,
    NodePayload<D, V, MerkleLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable,
    <NodePayload<D, V, MerkleLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable,
    V::Commitment: PartialEq + Eq,
{
    pub fn append(
        &mut self,
        elem: &NodePayload<D, V, MerkleLeafNode<D, V>>,
    ) -> ForestAppendProof<D, V> {
        self.n += 1;
        let mut n = self.n;
        let mut proof = ForestAppendProof::<D, V>::new();
        let mut tree =
            SparseMerkleTree::<NodePayload<D, V, MerkleLeafNode<D, V>>>::new_merkle_tree(&[
                elem.clone()
            ]);

        // 合并同层满树，同时收集被 pop 掉的树根的 (hash, vc)
        while n % 2 == 0 {
            let last_tree = self.trees.pop().unwrap();
            let last_root_payload = last_tree.get_root_raw();
            let last_root_hv = last_root_payload.get_internal().clone();
            proof.add(last_root_hv.hash, last_root_hv.vc);
            self.hashes.pop();
            self.vcs.pop();

            let root_node = Rc::new(RefCell::new(TreeNode::<
                NodePayload<D, V, MerkleLeafNode<D, V>>,
            >::new(NodeType::Internal)));
            SparseMerkleTree::<NodePayload<D, V, MerkleLeafNode<D, V>>>::set_children(
                root_node.clone(),
                last_tree.get_root_ref(),
                tree.get_root_ref(),
            );
            tree.set_root_node(root_node);
            tree.set_nodes_num(2 * last_tree.get_nodes_num() + 1);
            n /= 2;
        }
        self.trees.push(tree);

        // 记录合并前的 forest 前缀 (hash, vc) 到 proof 末尾（用来回推 pre_digest）
        proof.add(
            self.hashes.last().unwrap().clone(),
            self.vcs.last().unwrap().clone(),
        );

        //这里添加tree不是满树的时候的合并。只是把根节点合并，并不牵扯proof的合并

        // 更新“前缀栈”：把新树根并上去
        //使用add_vc的方法进行merge
        let new_root_payload = self.trees.last().unwrap().get_root_raw();
        let new_root = new_root_payload.get_internal().clone();
        self.hashes.push(HashVectorTreeNode::<D, V>::hash(
            self.hashes.last().unwrap(),
            &new_root.hash,
        ));
        self.vcs.push(HashVectorTreeNode::<D, V>::merge_vc(
            self.vcs.last().unwrap(),
            &new_root.vc,
        )); //这是最新的累计的vc,使用get_vc方法，具体可以看verify_append
        proof
    }

    pub fn verify_append(
        pre_digest: &ForestDigest<D, V>,
        digest: &ForestDigest<D, V>,
        elem: &NodePayload<D, V, MerkleLeafNode<D, V>>,
        proof: &ForestAppendProof<D, V>,
    ) -> bool {
        if pre_digest.get_size() + 1 != digest.get_size() {
            return false;
        }
        let hashes = proof.get_hashes();
        let vcs = proof.get_vcs();
        if hashes.is_empty() || hashes.len() != vcs.len() {
            return false;
        }

        // --- 形状检查：要求 hashes.len() - 1 == v2(n) ---
        // （和原来 for 循环里反复 n%2 检查 + 末尾要求奇数 是等价的）
        let mut n = digest.get_size();
        let mut popped = 0usize;
        while n % 2 == 0 {
            popped += 1;
            n /= 2;
        }
        if hashes.len() - 1 != popped {
            return false;
        }
        // （到这里 n 一定是奇数）

        // 1) 由 proof 哈希/承诺序列回推出 pre_digest
        // 哈希：从最后一个（前缀）开始，向前折叠 popped 棵树
        let mut h = hashes.last().unwrap().clone();
        for i in (0..popped).rev() {
            h = HashVectorTreeNode::<D, V>::hash(&h, &hashes[i]);
        }
        if cmp_vector(&h, pre_digest.get_hash()) != Ordering::Equal {
            return false;
        }
        // VC：同态加
        let mut c = vcs.last().unwrap().clone();
        for i in (0..popped).rev() {
            c = HashVectorTreeNode::<D, V>::merge_vc(&c, &vcs[i]);
        }
        if c != *pre_digest.get_vc() {
            return false;
        }

        // 2) 由 elem 与 proof 的 popped 树构造“当前树”的根 (hash, vc)
        let hv = elem.get_internal();
        let mut th = hv.hash.clone();
        let mut tc = hv.vc.clone();
        for i in 0..popped {
            th = HashVectorTreeNode::<D, V>::hash(&hashes[i], &th);
            tc = HashVectorTreeNode::<D, V>::merge_vc(&vcs[i], &tc);
        }

        // 3) 与“前缀”合并得到新 digest
        th = HashVectorTreeNode::<D, V>::hash(hashes.last().unwrap(), &th);
        c = HashVectorTreeNode::<D, V>::merge_vc(vcs.last().unwrap(), &tc);

        if cmp_vector(&th, digest.get_hash()) != Ordering::Equal {
            return false;
        }
        if c != *digest.get_vc() {
            return false;
        }

        true
    }

    pub fn get_index_location(tot: usize, index: usize) -> (usize, usize, ForestIndex) {
        let mut n = tot;
        let mut num_tree = 0;
        while n > 0 {
            if n % 2 == 1 {
                num_tree += 1;
            }
            n /= 2;
        }

        let mut tree_index = num_tree;
        let mut tree_size = 1;
        n = tot;
        let mut n_left = tot;
        loop {
            if n % 2 == 1 {
                if n_left - tree_size <= index {
                    return (
                        num_tree,
                        tree_size,
                        ForestIndex::new(tree_index - 1, index - (n_left - tree_size)),
                    );
                }
                n_left -= tree_size;
                tree_index -= 1;
            }
            tree_size *= 2;
            n /= 2;
        }
    }

    pub fn prove_index(&self, index: usize) -> Option<ForestIndexProof<D, V>> {
        if index >= self.n {
            return None;
        }

        let (_, tree_size, forest_id) = MTForest::<D, V>::get_index_location(self.n, index);
        let tree_id = forest_id.get_tree_id();
        let leaf_id = forest_id.get_leaf_id();
        let tree_height = log_2(tree_size);

        let mut proof = ForestIndexProof::<D, V>::new();

        // 1) forest 前缀（在第 tree_id 棵树之前的所有树的聚合）
        proof.add(self.hashes[tree_id].clone(), self.vcs[tree_id].clone());

        // 2) 更高层次的树的根依次加入（与原哈希版保持一致）
        for i in (tree_id + 2)..self.trees.len() {
            let root_payload = self.trees[i].get_root_raw();
            let root_hv = root_payload.get_internal().clone();
            proof.add(root_hv.hash, root_hv.vc);
        }

        // 3) 该树内的自顶向下的兄弟路径（每层一个）
        let mut node = self.trees[tree_id + 1].get_root_ref();
        let tree_index = TreeIndex::from_u64(tree_height, leaf_id as u64);
        for i in 0..tree_height {
            let next_node;
            if tree_index.get_bit(i) == 0 {
                let sib = node
                    .borrow()
                    .get_rch()
                    .unwrap()
                    .borrow()
                    .get_value()
                    .get_internal()
                    .clone();
                proof.add(sib.hash, sib.vc);
                next_node = node.borrow().get_lch().unwrap();
            } else {
                let sib = node
                    .borrow()
                    .get_lch()
                    .unwrap()
                    .borrow()
                    .get_value()
                    .get_internal()
                    .clone();
                proof.add(sib.hash, sib.vc);
                next_node = node.borrow().get_rch().unwrap();
            }
            node = next_node;
        }

        Some(proof)
    }

    pub fn verify_index(
        digest: &ForestDigest<D, V>,
        index: usize,
        elem: &NodePayload<D, V, MerkleLeafNode<D, V>>,
        proof: &ForestIndexProof<D, V>,
    ) -> bool {
        if index >= digest.get_size() {
            return false;
        }

        let (num_tree, tree_size, forest_id) =
            MTForest::<D, V>::get_index_location(digest.get_size(), index);
        let tree_height = log_2(tree_size);
        let tree_id = forest_id.get_tree_id();
        let leaf_id = forest_id.get_leaf_id();

        if num_tree - tree_id + tree_height != proof.get_hashes().len()
            || proof.get_hashes().len() != proof.get_vcs().len()
        {
            return false;
        }

        let hashes = proof.get_hashes();
        let vcs = proof.get_vcs();
        let tree_index = TreeIndex::from_u64(tree_height, leaf_id as u64);

        // 1) 先把叶到根的这棵树的根 (hash, vc) 拼出来
        let hv = elem.get_internal();
        let mut h = hv.hash.clone();
        let mut c = hv.vc.clone();
        for i in (0..tree_height).rev() {
            // 哈希需根据左右顺序，VC 加法交换律不区分顺序
            if tree_index.get_bit(i) == 0 {
                h = HashVectorTreeNode::<D, V>::hash(&h, &hashes[i + num_tree - tree_id]);
            } else {
                h = HashVectorTreeNode::<D, V>::hash(&hashes[i + num_tree - tree_id], &h);
            }
            c = HashVectorTreeNode::<D, V>::merge_vc(&c, &vcs[i + num_tree - tree_id]);
        }

        // 2) forest 级别把 prefix + higher trees 合并
        let mut fh = HashVectorTreeNode::<D, V>::hash(&hashes[0], &h);
        let mut fc = HashVectorTreeNode::<D, V>::merge_vc(&vcs[0], &c);

        for i in 1..num_tree - tree_id {
            fh = HashVectorTreeNode::<D, V>::hash(&fh, &hashes[i]);
            fc = HashVectorTreeNode::<D, V>::merge_vc(&fc, &vcs[i]);
        }

        cmp_vector(&fh, digest.get_hash()) == Ordering::Equal && fc == *digest.get_vc()
    }

    // 通过index获取到leaf node
    pub fn get_node_by_index(
        &self,
        index: usize,
    ) -> Option<NodePayload<D, V, MerkleLeafNode<D, V>>> {
        if index >= self.n {
            return None;
        }

        // 映射到具体哪一棵树、该树中的第几个叶子
        let (_num_tree, tree_size, forest_id) = MTForest::<D, V>::get_index_location(self.n, index);
        let tree_id = forest_id.get_tree_id();
        let leaf_id = forest_id.get_leaf_id();
        let height = log_2(tree_size);

        // 注意：trees[0] 是前缀占位；真正的第 tree_id 棵树在 trees[tree_id + 1]
        let mut node = self.trees[tree_id + 1].get_root_ref();
        let ti = TreeIndex::from_u64(height, leaf_id as u64);

        // 自顶向下按位走到叶子
        for i in 0..height {
            let next = if ti.get_bit(i) == 0 {
                node.borrow().get_lch().unwrap()
            } else {
                node.borrow().get_rch().unwrap()
            };
            node = next;
        }

        // 拿到叶子负载（克隆返回）
        let leaf = node.borrow().get_value().clone();
        Some(leaf)
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::forest::{ForestAppendProof, ForestDigest, ForestIndex, ForestIndexProof, MTForest};
    use crate::tree;
    use crate::vector::{remap_vector_index_to_root_of_unity_index, VcKzg};
    use crate::verilog_node::HashVectorTreeNode;
    use acc_kzg::{self, get_domain_size, new_vector};
    use acc_rsa::hash::blake3::Blake3;
    use ark_bls12_381::Bls12_381;
    use ark_ec::pairing::Pairing;
    use ark_ff::Zero;
    use ark_std::rand::Rng;
    use smtree::traits::Serializable;
    use std::fmt::Debug;
    use std::hash::Hash;

    #[test]
    fn test_serialize() {
        let forest_id = ForestIndex::new(10, 100);
        let serialized_forest_id = forest_id.serialize();
        let deserialized_forest_id = ForestIndex::deserialize(&serialized_forest_id);
        assert!(forest_id == deserialized_forest_id.unwrap());
    }

    #[test]
    fn test_forest_vc() {
        test_forest::<Blake3, Bls12_381>();
    }
    fn test_forest<D: Default + Debug + GeneralHasher, G: Pairing + Debug + Hash>() {
        let (pk, pp) = VcKzg::<G>::set_up(1026);
        let mut elems: Vec<NodePayload<D, VcKzg<G>, MerkleLeafNode<D, VcKzg<G>>>> = vec![];
        let mut elem = NodePayload::<D, VcKzg<G>, MerkleLeafNode<D, VcKzg<G>>>::default();
        let mut forest = MTForest::<D, VcKzg<G>>::default();
        let log_domain_size = get_domain_size(128);
        // let mut i = 0;
        for i in 0..128 {
            let mut remapped_evals = vec![G::ScalarField::zero(); 1 << log_domain_size];
            let remapped_index =
                remap_vector_index_to_root_of_unity_index(i as usize, log_domain_size);
            remapped_evals[remapped_index] = G::ScalarField::from((i as usize) as u32);
            let poly = new_vector::<G>(&remapped_evals);
            let com = pk.ck.commit(&poly);

            let value = G::ScalarField::from(i as u64);
            let delta = G::ScalarField::zero();
            let delta_all = G::ScalarField::zero();
            let position = i as usize;

            let leaf = MerkleLeafNode::<D, VcKzg<G>>::new_leaf(
                i as usize, position, value, delta, delta_all, com, None,
            );

            elem = NodePayload::<D, VcKzg<G>, MerkleLeafNode<D, VcKzg<G>>>::leaf(leaf);

            elems.push(elem.clone());
            // 追加前的 digest 序列化/反序列化一致性
            let pre_digest = forest.get_digest();
            let serialized_pre_digest = pre_digest.serialize();
            let deserialized_pre_digest =
                ForestDigest::<D, VcKzg<G>>::deserialize(&serialized_pre_digest);
            assert!(pre_digest == deserialized_pre_digest.unwrap());

            // append 的证明（序列化/反序列化 + 验证）
            let proof = forest.append(&elem);
            let serialized_proof = proof.serialize();
            let deserialized_proof =
                ForestAppendProof::<D, VcKzg<G>>::deserialize(&serialized_proof);
            assert!(proof == deserialized_proof.unwrap());
            assert!(MTForest::<D, VcKzg<G>>::verify_append(
                &pre_digest,
                &forest.get_digest(),
                &elem,
                &proof
            ));
        }

        // ===== 最终状态（n=128）：森林只剩一棵 128 的树 =====
        assert_eq!(forest.get_n(), 128);
        assert_eq!(forest.get_tree_num(), 1); // 你的实现中 get_tree_num() = trees.len() - 1

        // let mut tree_id = 1;
        // let mut leaf_id = 1;
        // let mut n_left = elems.len();
        // let mut tree_size = 1;
        // while tree_size < n_left {
        //     tree_size *= 2;
        // }
        for j in 0..elems.len() {
            let (_, _, forest_id) = MTForest::<D, VcKzg<G>>::get_index_location(forest.get_n(), j);
            let expected_forest_id = ForestIndex::new(0, j);
            assert!(forest_id == expected_forest_id);

            let proof = forest.prove_index(j);
            match proof {
                None => unreachable!(),
                Some(proof) => {
                    let serialized_proof = proof.serialize();
                    let deserialized_proof =
                        ForestIndexProof::<D, VcKzg<G>>::deserialize(&serialized_proof);
                    assert!(proof == deserialized_proof.unwrap());
                    assert!(MTForest::<D, VcKzg<G>>::verify_index(
                        &forest.get_digest(),
                        j,
                        &elems[j],
                        &proof
                    ));
                }
            }
        }
        assert!(forest.prove_index(elems.len()).is_none());
        // }
        let build_tree =
            SparseMerkleTree::<NodePayload<D, VcKzg<G>, MerkleLeafNode<D, VcKzg<G>>>>::new_merkle_tree(&elems);
        assert!(build_tree.get_root_raw() == forest.trees[1].get_root_raw());
    }
}
