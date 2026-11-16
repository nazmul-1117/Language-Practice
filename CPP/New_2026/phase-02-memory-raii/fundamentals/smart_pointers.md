# **1. Smart pointers in modern C++**

Smart pointers are classes from the C++ Standard Library that automatically manage dynamically allocated objects.

They are defined in:

```
#include <memory>
```

There are three primary smart pointers:

`std::unique_ptr`

Exclusive ownership

One owner. Automatically destroys the object when ownership ends.

`std::shared_ptr`

Shared ownership

Multiple owners. Destroys the object when the last owner disappears.

`std::weak_ptr`

Non-owning observer

Observes an object managed by `shared_ptr` without keeping it alive.

## **2. Complete smart pointer reference**

| Operation           | unique_ptr    | shared_ptr    | weak_ptr |
| ------------------- | ------------- | ------------- | -------- |
| Default constructor | Yes           | Yes           | Yes      |
| `make_*` factory    | `make_unique` | `make_shared` | No       |
| Copy constructor    | No            | Yes           | Yes      |
| Move constructor    | Yes           | Yes           | Yes      |
| `get()`             | Yes           | Yes           | No       |
| `reset()`           | Yes           | Yes           | Yes      |
| `swap()`            | Yes           | Yes           | Yes      |
| `release()`         | Yes           | No            | No       |
| `lock()`            | No            | No            | Yes      |
| `use_count()`       | No            | Yes           | Yes      |
| `expired()`         | No            | No            | Yes      |
| `operator bool`     | Yes           | Yes           | No       |
| `operator*`, `->`   | Yes           | Yes           | No       |
| `owner_before()`    | No            | Yes           | Yes      |

A few additional details:

- `unique_ptr` supports custom deleters.
- `shared_ptr` supports custom deleters and aliasing constructors.
- `weak_ptr` supports ownership comparisons.
- C++26 adds `owner_equal()` and `owner_hash()` to smart-pointer ownership comparisons. They are not C++23 features.

# **3. Complete C++23 learning project**

I'd recommend separating each smart pointer into its own function, as you've already started doing.

I've also added a few important topics that weren't in your original code:

- Custom deleters.
- `unique_ptr` array ownership.
- `shared_ptr` reference counting.
- `weak_ptr` ownership comparison.
- Circular reference problem.
- `weak_ptr` solution to circular references.
- Safe access and object lifetime.

Save this as `smart_pointers.cpp`.

```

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

```

**Important observation about Exercise 4:** The `circular_reference()` example intentionally demonstrates a memory leak. The two nodes retain each other through `shared_ptr`. The program intentionally does not attempt to break the cycle.

For actual testing, you can run the circular-reference example separately and use a leak detector.

# **4. When should you use each smart pointer?**

This is probably the most important part of learning smart pointers. Don't memorize methods without understanding ownership.

## `unique_ptr`**&#x20;— Default choice**

Use it when an object should have exactly one owner.

**Real-world examples:**

- A class owns its database connection.
- A game object owns its rendering resource.
- A class owns a dynamically allocated object.
- A function creates a resource and transfers ownership to another function.

```
class Engine
{
public:
    void start()
    {
        std::println("Engine started");
    }
};

class Car
{
private:
    std::unique_ptr<Engine> engine;

public:
    Car()
        : engine(std::make_unique<Engine>())
    {}

    void start()
    {
        engine->start();
    }
};
```

Here, `Car` exclusively owns its `Engine`.

## `shared_ptr`**&#x20;— Shared ownership**

Use it when multiple independent objects genuinely need to share the lifetime of the same resource.

**Real-world examples:**

- A shared application resource.
- A shared game asset.
- A shared configuration object.
- A shared object used by multiple asynchronous tasks.

```
class Model
{
public:
    void predict()
    {
        std::println("Making prediction...");
    }
};

int main()
{
    auto model = std::make_shared<Model>();

    auto task1 = model;
    auto task2 = model;

    task1->predict();
    task2->predict();

    std::println("Owners: {}", model.use_count());
}
```

All three pointers share ownership of the same model.

## `weak_ptr`**&#x20;— Non-owning observation**

Use it when you want to observe an object without extending its lifetime.

**Real-world examples:**

- Parent-child relationships.
- Cache systems.
- Event listeners.
- Callbacks.
- Breaking circular references.
- Observing an object that may already have been destroyed.

```
class User
{
public:
    std::string name = "Nazmul";
};

int main()
{
    std::weak_ptr<User> observer;

    {
        auto user = std::make_shared<User>();

        observer = user;

        if (auto locked = observer.lock())
        {
            std::println("User: {}", locked->name);
        }
    }

    if (auto locked = observer.lock())
    {
        std::println("User: {}", locked->name);
    }
    else
    {
        std::println("User no longer exists!");
    }
}
```

The observer doesn't keep the user alive.

## **5. Comparison: Which one should you choose?**

| Situation                              | Recommended                                         |
| -------------------------------------- | --------------------------------------------------- |
| One class owns an object               | `unique_ptr`                                        |
| Ownership needs transferring           | `unique_ptr`                                        |
| Multiple objects share lifetime        | `shared_ptr`                                        |
| Observe shared object without owning   | `weak_ptr`                                          |
| Avoid circular shared ownership        | `weak_ptr`                                          |
| Temporary access to an existing object | Reference or raw pointer, if lifetime is guaranteed |

My recommendation: **Prefer&#x20;**`unique_ptr`**&#x20;by default. Use&#x20;**`shared_ptr`**&#x20;only when shared ownership is genuinely necessary. Use&#x20;**`weak_ptr`**&#x20;when you need non-owning access to a shared resource.**

# **6. Common mistakes to avoid**

| Mistake                                                  | Why it's problematic                      |
| -------------------------------------------------------- | ----------------------------------------- |
| Copying a `unique_ptr`                                   | Exclusive ownership doesn't allow copying |
| Using `delete ptr.get()`                                 | Can cause double deletion                 |
| Forgetting to delete after `release()`                   | Memory leak                               |
| Creating multiple `shared_ptr` from the same raw pointer | Can cause double deletion                 |
| Dereferencing an expired weak pointer                    | Undefined behavior                        |
| Using `shared_ptr` everywhere                            | Unnecessary ownership and overhead        |
| Creating circular `shared_ptr` relationships             | Memory leaks                              |

One particularly important example:

```
auto ptr1 = std::make_shared<int>(100);

// WRONG:
std::shared_ptr<int> ptr2(ptr1.get());
```

Never do this. Both pointers independently believe they own the same raw allocation, potentially causing double deletion.

Instead:

```
auto ptr2 = ptr1;
```

This correctly shares ownership.

# **7. Official documentation and learning resources**

These are useful references to keep bookmarked.

[image](https://www.google.com/s2/favicons?domain=https://en.cppreference.com\&sz=32)

**cppreference — Smart Pointers**

Recommended

The most useful technical reference for C++ library functions, overloads, constructors, and standard-version support.

- [std::unique_ptr](https://en.cppreference.com/w/cpp/memory/unique_ptr?utm_source=chatgpt.com)
- [std::shared_ptr](https://en.cppreference.com/w/cpp/memory/shared_ptr?utm_source=chatgpt.com)
- [std::weak_ptr](https://en.cppreference.com/w/cpp/memory/weak_ptr?utm_source=chatgpt.com)

  [image](https://www.google.com/s2/favicons?domain=https://www.learncpp.com\&sz=32)

  **LearnCpp**

  Beginner-friendly explanations with practical examples.
- [LearnCpp tutorials](https://www.learncpp.com/?utm_source=chatgpt.com)

  [image](https://www.google.com/s2/favicons?domain=https://eel.is\&sz=32)

  **C++ Working Draft**

  For understanding the actual language and standard library specifications.
- [Unique pointer specification](https://eel.is/c++draft/unique.ptr?utm_source=chatgpt.com)
- [Shared and weak pointer specification](https://eel.is/c++draft/util.smartptr.shared?utm_source=chatgpt.com)

# **8. Compile and run your project**

Since you're using C++23 and `std::println`, make sure your compiler and standard library support `<print>`.

For GCC:

```
g++ -std=c++23 -Wall -Wextra -Wpedantic -g smart_pointers.cpp -o smart_pointers
```

Run:

```
./smart_pointers
```

For memory-leak investigation, you can additionally use AddressSanitizer:

```
g++ -std=c++23 -g -fsanitize=address -fno-omit-frame-pointer smart_pointers.cpp -o smart_pointers
```

# **9. Your next learning roadmap**

After completing this project, I'd recommend this sequence:

1. **Smart pointer fundamentals**

   Current topic

   Ownership, constructors, assignment, reset, swap, release, lock.
2. **RAII (Resource Acquisition Is Initialization)**

   Object lifetime, constructors, destructors, automatic resource management.
3. **Custom deleters**

   Managing files, sockets, and other non-memory resources.
4. **Move semantics**

   Lvalues, rvalues, `std::move`, move constructors, move assignment.
5. **Circular references**

   Ownership graphs, memory leaks, and weak references.
6. **Advanced memory management**

   Control blocks, aliasing constructors, `std::enable_shared_from_this`, and custom allocators.

**One important learning exercise:** Compile the complete project and observe the destructors in the circular-reference examples. The difference between `Node destroyed!` and `SafeNode destroyed!` will help you understand exactly why `weak_ptr` exists.

My suggestion is to master `unique_ptr`, `shared_ptr`, and `weak_ptr` before moving into `std::move`, move constructors, and advanced RAII. They are closely connected.

> Generated by ChatGPT
