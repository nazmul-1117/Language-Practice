
#include <iostream>
#include <memory>
#include <print>
#include <utility>

// ============================================================
// 1. UNIQUE POINTER
// ============================================================

void unique_pointers(const int& value)
{
    std::println("\n========== UNIQUE POINTER ==========");

    // A. Creation
    auto up1 = std::make_unique<int>(value);

    std::println("1. Creation");
    std::println("Value: {}", *up1);
    std::println("Address: {}", static_cast<const void*>(up1.get()));

    // B. get()
    int* raw = up1.get();

    std::println("\n2. get()");
    std::println("Raw pointer value: {}", *raw);

    // IMPORTANT: raw does not own the memory.
    // Do not delete raw here.

    // C. operator bool
    std::println("\n3. operator bool");
    std::println("Is valid: {}", static_cast<bool>(up1));

    // D. Move ownership
    auto up2 = std::move(up1);

    std::println("\n4. Move ownership");
    std::println("UP1 empty: {}", up1 == nullptr);
    std::println("UP2 value: {}", *up2);

    // E. swap()
    auto up3 = std::make_unique<int>(2222);

    up2.swap(up3);

    std::println("\n5. swap()");
    std::println("UP2: {}", *up2);
    std::println("UP3: {}", *up3);

    // F. reset()
    up2.reset();

    std::println("\n6. reset()");
    std::println("UP2 empty: {}", up2 == nullptr);

    // G. release()
    int* released = up3.release();

    std::println("\n7. release()");
    std::println("UP3 empty: {}", up3 == nullptr);
    std::println("Released value: {}", *released);

    // release() transfers responsibility to us.
    delete released;
    released = nullptr;

    // H. Custom deleter
    auto customDeleter = [](int* ptr)
    {
        std::println("Custom deleter called!");
        delete ptr;
    };

    std::unique_ptr<int, decltype(customDeleter)> up4(
        new int(500),
        customDeleter
    );

    std::println("\n8. Custom deleter");
    std::println("UP4: {}", *up4);

    // I. Array unique_ptr
    auto arr = std::make_unique<int[]>(5);

    for (int i = 0; i < 5; ++i)
        arr[i] = (i + 1) * 10;

    std::println("\n9. Array unique_ptr");

    for (int i = 0; i < 5; ++i)
        std::print("{} ", arr[i]);

    std::println("\n\nUnique pointer completed!");
}


// ============================================================
// 2. SHARED POINTER
// ============================================================

void shared_pointers(const int& value)
{
    std::println("\n========== SHARED POINTER ==========");

    // A. Creation
    auto sp1 = std::make_shared<int>(value);

    std::println("1. Creation");
    std::println("Value: {}", *sp1);
    std::println("Count: {}", sp1.use_count());

    // B. Copy ownership
    auto sp2 = sp1;

    std::println("\n2. Copy ownership");
    std::println("Count: {}", sp1.use_count());

    // C. Another owner
    auto sp3 = sp2;

    std::println("\n3. Another owner");
    std::println("Count: {}", sp1.use_count());

    // D. get()
    int* raw = sp1.get();

    std::println("\n4. get()");
    std::println("Raw pointer value: {}", *raw);

    // E. operator bool
    std::println("\n5. operator bool");
    std::println("Is valid: {}", static_cast<bool>(sp1));

    // F. Move ownership
    auto sp4 = std::move(sp3);

    std::println("\n6. Move ownership");
    std::println("SP3 empty: {}", sp3 == nullptr);
    std::println("SP4 value: {}", *sp4);
    std::println("Count: {}", sp1.use_count());

    // G. reset()
    sp2.reset();

    std::println("\n7. reset()");
    std::println("SP2 empty: {}", sp2 == nullptr);
    std::println("Count: {}", sp1.use_count());

    // H. swap()
    auto sp5 = std::make_shared<int>(2222);

    sp1.swap(sp5);

    std::println("\n8. swap()");
    std::println("SP1: {}", *sp1);
    std::println("SP5: {}", *sp5);

    std::println("SP1 count: {}", sp1.use_count());
    std::println("SP5 count: {}", sp5.use_count());

    // I. reset all owners of the original object
    sp4.reset();
    sp5.reset();

    std::println("\n9. Release ownership");
    std::println("SP4 empty: {}", sp4 == nullptr);
    std::println("SP5 empty: {}", sp5 == nullptr);

    // J. Custom deleter
    auto deleter = [](int* ptr)
    {
        std::println("Shared custom deleter called!");
        delete ptr;
    };

    std::shared_ptr<int> sp6(new int(999), deleter);

    std::println("\n10. Custom deleter");
    std::println("SP6: {}", *sp6);

    // sp6 automatically invokes its deleter at destruction.

    std::println("\nShared pointer completed!");
}


// ============================================================
// 3. WEAK POINTER
// ============================================================

void weak_pointers(const int& value)
{
    std::println("\n========== WEAK POINTER ==========");

    // A. Default constructor
    std::weak_ptr<int> w1;

    std::println("1. Default constructor");
    std::println("Expired: {}", w1.expired());
    std::println("Use count: {}", w1.use_count());

    // B. Create shared pointer
    auto sp1 = std::make_shared<int>(value);

    // C. Constructor from shared_ptr
    std::weak_ptr<int> w2(sp1);

    // D. Assignment from shared_ptr
    std::weak_ptr<int> w3;
    w3 = sp1;

    std::println("\n2. Constructor and assignment");
    std::println("W2 expired: {}", w2.expired());
    std::println("W2 count: {}", w2.use_count());

    // E. lock()
    std::println("\n3. lock()");

    if (auto locked = w2.lock())
    {
        std::println("Object value: {}", *locked);
        std::println("Shared owners: {}", w2.use_count());
    }

    // F. Copy constructor
    std::weak_ptr<int> w4(w2);

    // G. Copy assignment
    std::weak_ptr<int> w5;
    w5 = w2;

    std::println("\n4. Copy operations");
    std::println("W4 expired: {}", w4.expired());
    std::println("W5 count: {}", w5.use_count());

    // H. Move assignment
    std::weak_ptr<int> w6;
    w6 = std::move(w5);

    std::println("\n5. Move assignment");
    std::println("W5 expired: {}", w5.expired());
    std::println("W6 count: {}", w6.use_count());

    // I. owner_before()
    auto independent = std::make_shared<int>(value);

    std::weak_ptr<int> w7(independent);

    bool sameOwner =
        !w2.owner_before(w3) &&
        !w3.owner_before(w2);

    bool differentOwner =
        w2.owner_before(w7) ||
        w7.owner_before(w2);

    std::println("\n6. owner_before()");
    std::println("W2 and W3 same owner: {}", sameOwner);
    std::println("W2 and W7 different owners: {}", differentOwner);

    // J. swap()
    auto another = std::make_shared<int>(500);

    std::weak_ptr<int> w8(another);

    w1.swap(w8);

    std::println("\n7. swap()");
    std::println("W1 expired: {}", w1.expired());
    std::println("W8 expired: {}", w8.expired());

    // K. reset()
    w2.reset();

    std::println("\n8. reset()");
    std::println("W2 expired: {}", w2.expired());
    std::println("W2 count: {}", w2.use_count());

    // L. Expiration after shared ownership ends
    std::weak_ptr<int> w9;

    {
        auto temp = std::make_shared<int>(999);
        w9 = temp;

        std::println("\n9. Object lifetime");
        std::println("Inside block expired: {}", w9.expired());
        std::println("Inside block value: {}", *w9.lock());
    }

    std::println("Outside block expired: {}", w9.expired());

    if (auto locked = w9.lock())
    {
        std::println("Value: {}", *locked);
    }
    else
    {
        std::println("Weak pointer has expired!");
    }

    // M. Non-member swap
    std::weak_ptr<int> a(sp1);
    std::weak_ptr<int> b(independent);

    std::swap(a, b);

    std::println("\n10. std::swap()");
    std::println("Swap completed!");

    std::println("\nWeak pointer completed!");
}


// ============================================================
// 4. CIRCULAR REFERENCE PROBLEM
// ============================================================

struct Node
{
    std::shared_ptr<Node> next;

    ~Node()
    {
        std::println("Node destroyed!");
    }
};

void circular_reference()
{
    std::println("\n========== CIRCULAR REFERENCE ==========");

    auto first = std::make_shared<Node>();
    auto second = std::make_shared<Node>();

    first->next = second;
    second->next = first;

    std::println("First count: {}", first.use_count());
    std::println("Second count: {}", second.use_count());

    // When first and second go out of scope,
    // each object still owns the other.
    // Neither object is destroyed.
}


// ============================================================
// 5. SOLVING CIRCULAR REFERENCE WITH WEAK_PTR
// ============================================================

struct SafeNode
{
    std::weak_ptr<SafeNode> next;

    ~SafeNode()
    {
        std::println("SafeNode destroyed!");
    }
};

void solve_circular_reference()
{
    std::println("\n========== WEAK POINTER SOLUTION ==========");

    auto first = std::make_shared<SafeNode>();
    auto second = std::make_shared<SafeNode>();

    first->next = second;
    second->next = first;

    std::println("First count: {}", first.use_count());
    std::println("Second count: {}", second.use_count());

    // No circular ownership.
    // Both objects will be destroyed automatically.
}


// ============================================================
// MAIN
// ============================================================

int main()
{
    constexpr int value = 161226;

    unique_pointers(value);
    shared_pointers(value);
    weak_pointers(value);

    circular_reference();
    solve_circular_reference();

    std::println("\n========== PROGRAM FINISHED ==========");

    return 0;
}
