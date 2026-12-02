use std::cell::{Cell, Ref, RefCell};
use std::fmt::{Display, Formatter};
use std::rc::Rc;

pub trait ValueSpot {
    type Value;

    fn with_value<R>(&self, f: impl FnOnce(&Self::Value) -> R) -> R;
    fn set_value(&self, v: Self::Value);
}
impl<T: Copy> ValueSpot for Cell<T> {
    type Value = T;

    fn with_value<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        f(&self.get())
    }
    fn set_value(&self, v: Self::Value) {
        self.set(v)
    }
}
impl<T> ValueSpot for RefCell<T> {
    type Value = T;

    fn with_value<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        f(&self.borrow())
    }

    fn set_value(&self, v: Self::Value) {
        *self.borrow_mut() = v
    }
}

/// 循环引用本身不会 panic 但是在回收时需要调用方手动打断循环
pub struct LinkedNode<T> {
    v: T,
    next: RefCell<Option<Rc<Self>>>,
}
impl<T> LinkedNode<T> {
    fn new_raw(v: T) -> LinkedNode<T> {
        LinkedNode {
            v,
            next: RefCell::new(None),
        }
    }
    pub fn next(&self) -> Option<Rc<Self>> {
        self.next.borrow().as_ref().map(Rc::clone)
    }
    pub fn set_next(&self, next: Option<Rc<Self>>) {
        *self.next.borrow_mut() = next;
    }
    pub fn link_next_node(&self, next: Self) -> Rc<Self> {
        let rc = Rc::new(next);
        self.set_next(Some(Rc::clone(&rc)));
        rc
    }
    pub fn clear_next(&self) {
        self.set_next(None);
    }
    pub fn has_next(&self) -> bool {
        self.next.borrow().is_some()
    }
    /// 清空当前节点和全部后继节点的 `next` 指针，即使后继节点与其他节点共享。
    /// 共享节点本身仍由其他 `Rc` 持有；要回收它们，需要先释放所有强引用。
    pub fn clear_all(&self) {
        let mut next = self.next();
        self.clear_next();
        while let Some(node) = next {
            next = node.next();
            node.clear_next();
        }
    }
}
impl<T: Copy> LinkedNode<Cell<T>> {
    pub fn new(v: T) -> Self {
        Self::new_raw(Cell::new(v))
    }
    pub fn rc(v: T) -> Rc<Self> {
        Rc::new(Self::new(v))
    }
    pub fn value(&self) -> T {
        self.v.get()
    }
    pub fn link_next(&self, next: T) -> Rc<Self> {
        self.link_next_node(Self::new(next))
    }
}
impl<T> LinkedNode<RefCell<T>> {
    pub fn new_ref(v: T) -> Self {
        Self::new_raw(RefCell::new(v))
    }
    pub fn rc_ref(v: T) -> Rc<Self> {
        Rc::new(Self::new_ref(v))
    }
    pub fn value(&self) -> Ref<'_, T> {
        self.v.borrow()
    }
    pub fn link_next(&self, next: T) -> Rc<Self> {
        self.link_next_node(Self::new_ref(next))
    }
}
impl<C: ValueSpot> LinkedNode<C> {
    pub fn with_value<R>(&self, f: impl FnOnce(&C::Value) -> R) -> R {
        self.v.with_value(f)
    }
    pub fn set_value(&self, v: C::Value) {
        self.v.set_value(v)
    }
}
impl<C: ValueSpot> Display for LinkedNode<C>
where
    C::Value: Display,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.with_value(|v| write!(f, "LinkedNode({v})"))?;
        let mut shown = 1;
        let mut next = self.next();
        while let Some(node) = next {
            if shown == 5 {
                write!(f, " -> ...more")?;
                break;
            }
            node.with_value(|v| write!(f, " -> LinkedNode({v})"))?;
            next = node.next();
            shown += 1;
        }
        Ok(())
    }
}
impl<T> Drop for LinkedNode<T> {
    fn drop(&mut self) {
        #[cfg(feature = "trace-drop")]
        println!("drop LinkedNode()");

        // 迭代释放后继链，避免长链表递归 drop 导致栈溢出
        let mut next = self.next.get_mut().take();
        while let Some(node) = next {
            match Rc::try_unwrap(node) {
                Ok(mut node) => next = node.next.get_mut().take(),
                Err(_) => break,
            }
        }
    }
}
impl<T: ValueSpot + Default> Default for LinkedNode<T> {
    fn default() -> Self {
        Self::new_raw(T::default())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Weak;
    trait RefPrint {
        fn print(&self, pre: &str);
    }
    impl<T> RefPrint for Rc<T> {
        fn print(&self, pre: &str) {
            println!(
                "{} = strong {} weak {}",
                pre,
                Rc::strong_count(self),
                Rc::weak_count(self)
            )
        }
    }
    impl<T> RefPrint for Weak<T> {
        fn print(&self, pre: &str) {
            println!(
                "{} = strong {} weak {}",
                pre,
                Weak::strong_count(self),
                Weak::weak_count(self)
            )
        }
    }
    #[test]
    fn test_node() {
        let l0: LinkedNode<Cell<i32>> = LinkedNode::default();
        println!("l0 = {}", l0);
        let l1 = LinkedNode::new(1);
        let l2 = LinkedNode::rc(2);
        l1.set_next(Rc::clone(&l2).into());
        assert_eq!(l1.next().unwrap().value(), l2.value());
        let _ = l2.link_next(3);
        println!("l1 = {l1}");
        assert_eq!(l2.next().unwrap().value(), 3);
        l2.print("l2.ref");
        drop(l2);
        l1.set_value(10);
        assert_eq!(l1.value(), 10);
        if let Some(l2) = l1.next() {
            l2.print("l2.ref");
            println!("l1.next = {}", l2);
            l2.set_value(20);
            println!("l1 = {l1}");
        }
        let l4 = l1.link_next_node(LinkedNode::new(4));
        println!("l1 = {}", l1);
        l4.print("l4.ref");
        assert!(l1.has_next());
        l1.set_next(None);
        assert!(!l1.has_next());
        let l4w = Rc::downgrade(&l4);
        drop(l4);
        l4w.print("l4.ref");
    }

    /// 用一组值构造以 [0] 为头的 Cell 链表。
    fn cell_chain(values: &[i32]) -> LinkedNode<Cell<i32>> {
        let (&first, rest) = values.split_first().expect("chain must not be empty");
        let head = LinkedNode::new(first);
        let mut tail: Option<Rc<LinkedNode<Cell<i32>>>> = None;
        for &value in rest {
            tail = Some(match tail {
                Some(node) => node.link_next(value),
                None => head.link_next(value),
            });
        }
        head
    }

    #[test]
    fn display_cell_chain() {
        let head = cell_chain(&[1, 2, 3]);
        assert_eq!(
            format!("{head}"),
            "LinkedNode(1) -> LinkedNode(2) -> LinkedNode(3)"
        );
    }

    #[test]
    fn display_truncates_after_five_successors() {
        let head = cell_chain(&[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            format!("{head}"),
            "LinkedNode(0) -> LinkedNode(1) -> LinkedNode(2) -> LinkedNode(3) -> LinkedNode(4) -> ...more"
        );
    }

    #[test]
    fn refcell_values_are_shared_mutable() {
        let head: LinkedNode<RefCell<String>> = LinkedNode::new_ref("hello".to_string());
        let second = head.link_next("world".to_string());
        let standalone = LinkedNode::rc_ref("solo".to_string());

        assert_eq!(standalone.value().as_str(), "solo");
        assert_eq!(head.value().as_str(), "hello");
        head.set_value("hi".to_string());
        assert_eq!(head.value().as_str(), "hi");
        assert_eq!(head.with_value(|value| value.len()), 2);
        assert_eq!(format!("{head}"), "LinkedNode(hi) -> LinkedNode(world)");
        assert_eq!(second.value().as_str(), "world");
    }

    #[test]
    fn default_and_basic_accessors() {
        let node: LinkedNode<Cell<i32>> = LinkedNode::default();
        assert_eq!(node.value(), 0);
        assert!(!node.has_next());
        assert!(node.next().is_none());

        let node = LinkedNode::new(1);
        node.set_value(2);
        assert_eq!(node.value(), 2);
    }

    #[test]
    fn clear_next_detaches_successor() {
        let head = LinkedNode::new(0);
        let second = head.link_next(1);

        assert!(head.has_next());
        assert_eq!(head.next().unwrap().value(), 1);

        head.clear_next();
        assert!(!head.has_next());
        assert_eq!(second.value(), 1);
    }

    #[test]
    fn link_next_node_can_share_a_successor() {
        let head = LinkedNode::new(0);
        let shared = LinkedNode::rc(1);
        let tail = shared.link_next(2);
        head.set_next(Some(Rc::clone(&shared)));

        assert_eq!(
            format!("{head}"),
            "LinkedNode(0) -> LinkedNode(1) -> LinkedNode(2)"
        );
        assert_eq!(format!("{shared}"), "LinkedNode(1) -> LinkedNode(2)");

        drop(head);
        assert_eq!(shared.next().unwrap().value(), 2);
        drop(shared);
        drop(tail);
    }

    #[test]
    fn drop_keeps_shared_successor_alive() {
        let head = LinkedNode::new(0);
        let shared = LinkedNode::rc(1);
        let tail = shared.link_next(2);
        let weak_tail = Rc::downgrade(&tail);
        head.set_next(Some(Rc::clone(&shared)));

        drop(head);
        assert!(weak_tail.upgrade().is_some());
        assert_eq!(shared.next().unwrap().value(), 2);

        drop(shared);
        assert!(weak_tail.upgrade().is_some());

        drop(tail);
        assert!(weak_tail.upgrade().is_none());
    }

    #[test]
    fn clear_next_breaks_self_cycle() {
        let node = LinkedNode::rc(1);
        node.set_next(Some(Rc::clone(&node)));
        assert_eq!(Rc::strong_count(&node), 2);

        let weak = Rc::downgrade(&node);
        node.clear_next();
        assert_eq!(Rc::strong_count(&node), 1);

        drop(node);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn clear_all_releases_unique_chain() {
        let head = LinkedNode::new(0);
        let first = head.link_next(1);
        let second = first.link_next(2);
        let weak_first = Rc::downgrade(&first);
        let weak_second = Rc::downgrade(&second);

        drop(first);
        drop(second);
        head.clear_all();

        assert!(weak_first.upgrade().is_none());
        assert!(weak_second.upgrade().is_none());
    }

    #[test]
    fn clear_all_clears_shared_cycle() {
        let head = LinkedNode::new(0);
        let a = LinkedNode::rc(1);
        let b = LinkedNode::rc(2);
        head.set_next(Some(Rc::clone(&a)));
        a.set_next(Some(Rc::clone(&b)));
        b.set_next(Some(Rc::clone(&a)));

        let weak_a = Rc::downgrade(&a);
        let weak_b = Rc::downgrade(&b);
        head.clear_all();

        assert!(a.next().is_none());
        assert!(b.next().is_none());

        drop(a);
        drop(b);
        assert!(weak_a.upgrade().is_none());
        assert!(weak_b.upgrade().is_none());
    }

    #[test]
    fn drop_long_chain_is_iterative() {
        let head = LinkedNode::new(0usize);
        let mut tail = head.link_next(1);
        for value in 2..100_000 {
            tail = tail.link_next(value);
        }

        drop(tail);
        drop(head);
    }
}
