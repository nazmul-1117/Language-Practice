# **Phase 2: Memory Management + RAII in C++**

My recommendation is to start this phase by understanding **how C++ manages memory**, not by jumping directly into `new`, `delete`, or smart pointers.

This phase is one of the most important milestones in your journey toward C++ Networking and Unreal Engine.

By the end, you should be able to:

- Understand where objects live in memory.
- Understand object lifetime and ownership.
- Allocate and release dynamic memory.
- Avoid memory leaks, dangling pointers, and double deletion.
- Apply RAII to manage resources automatically.
- Use `unique_ptr`, `shared_ptr`, and `weak_ptr` correctly.

## **1. Your learning sequence**

Follow this order rather than studying everything simultaneously.

1. **Memory fundamentals**
   - Stack vs Heap
   - Memory allocation
   - Object lifetime
   - Scope and lifetime
2. **Dynamic memory**
   - `new` and `delete`
   - `new[]` and `delete[]`
   - Dynamic object creation
   - Memory leaks
3. **Memory problems**
   - Dangling pointers
   - Wild pointers
   - Null pointers
   - Double deletion
   - Use-after-free
4. **RAII**
   - Resource Acquisition Is Initialization
   - Constructor and destructor
   - Resource ownership
   - Scope-based resource management
5. **Smart pointers**
   - `std::unique_ptr`
   - `std::shared_ptr`
   - `std::weak_ptr`
   - Ownership transfer
6. **Practical application**
   - Resource Manager
   - File Manager
   - Dynamic Array Manager

## **2. Start with memory fundamentals**

First, understand this simple concept:

When your C++ program runs, it uses memory to store variables, objects, and other data.

Two important memory areas to understand are:

## **Stack**

Automatic storage

- Local variables
- Function parameters
- Automatic object lifetime
- Managed automatically

## **Heap**

Dynamic storage

- Dynamically allocated objects
- Dynamic lifetime
- Explicit or automatic resource management
- Ownership matters

Example:

```
#include <iostream>
using namespace std;

int main()
{
    int x = 10;             // Automatic local variable

    int* ptr = new int(20); // Dynamic allocation

    cout << x << endl;
    cout << *ptr << endl;

    delete ptr;             // Release allocated memory

    return 0;
}
```

Understand these differences:

| Concept    | `x`           | `*ptr`         |
| ---------- | ------------- | -------------- |
| Storage    | Automatic     | Dynamic        |
| Allocation | Automatically | `new`          |
| Release    | Automatically | `delete`       |
| Lifetime   | Scope-based   | Until released |

Note: Stack and heap are useful conceptual models. The C++ standard formally describes storage duration rather than requiring every implementation to use these exact physical memory regions.

## **3. Understand object lifetime**

Consider:

```
#include <iostream>
using namespace std;

class Student
{
public:
    Student()
    {
        cout << "Constructor called\n";
    }

    ~Student()
    {
        cout << "Destructor called\n";
    }
};

int main()
{
    cout << "Program started\n";

    {
        Student s1;
        cout << "Inside scope\n";
    }

    cout << "Outside scope\n";

    return 0;
}
```

Expected output:

```
Program started
Constructor called
Inside scope
Destructor called
Outside scope
```

**Important:** When an automatic object goes out of scope, its destructor is automatically called.

This is the foundation of RAII.

## **4. Understand memory leaks**

A memory leak happens when dynamically allocated memory is no longer needed but is never released.

Example of a memory leak:

```
int main()
{
    int* ptr = new int(100);

    ptr = nullptr;

    return 0;
}
```

What happened?

1. `new int(100)` allocated memory.
2. `ptr` stored its address.
3. `ptr = nullptr` overwrote that address.
4. You lost access to the allocated memory without releasing it.

The solution in this simple example:

```
int* ptr = new int(100);

delete ptr;
ptr = nullptr;
```

But manually managing memory everywhere is error-prone. That's why C++ has RAII and smart pointers.

## **5. Start learning RAII**

Very important concept

RAII stands for **Resource Acquisition Is Initialization**.

In simple terms:

> Acquire a resource when an object is initialized, and release that resource automatically when the object is destroyed.

Resources can include:

- Dynamically allocated memory.
- Files.
- Network connections.
- Mutex locks.
- Other operating-system resources.

Example:

```
#include <iostream>
using namespace std;

class Resource
{
public:
    Resource()
    {
        cout << "Resource acquired\n";
    }

    ~Resource()
    {
        cout << "Resource released\n";
    }
};

int main()
{
    {
        Resource r;
        cout << "Using resource\n";
    }

    cout << "Program continues\n";
}
```

Output:

```
Resource acquired
Using resource
Resource released
Program continues
```

Notice that you never manually called the destructor.

It happens automatically when the object leaves its scope.

**This is the core idea of RAII.**

## **6. Learn smart pointers**

Once you understand RAII, move to smart pointers.

C++ provides three major smart pointers through the `<memory>` header.

### **A.&#x20;**`std::unique_ptr`

One object has one exclusive owner.

```
#include <iostream>
#include <memory>
using namespace std;

int main()
{
    unique_ptr<int> ptr = make_unique<int>(100);

    cout << *ptr << endl;

    return 0;
}
```

When `ptr` goes out of scope, the allocated memory is automatically released.

You don't need `delete`.

### **B.&#x20;**`std::shared_ptr`

Multiple smart pointers can share ownership of one object.

```
#include <iostream>
#include <memory>
using namespace std;

int main()
{
    shared_ptr<int> p1 = make_shared<int>(100);

    shared_ptr<int> p2 = p1;

    cout << p1.use_count() << endl;

    return 0;
}
```

Output:

```
2
```

Both pointers share ownership.

When the last owning `shared_ptr` is destroyed, the object is released.

### **C.&#x20;**`std::weak_ptr`

A non-owning reference to an object managed by `shared_ptr`.

It does not increase the reference count.

```
#include <iostream>
#include <memory>
using namespace std;

int main()
{
    auto p1 = make_shared<int>(100);

    weak_ptr<int> p2 = p1;

    if (auto temp = p2.lock())
    {
        cout << *temp << endl;
    }

    return 0;
}
```

`lock()` attempts to obtain a temporary shared owner. If the object has already been destroyed, it returns an empty pointer.

### **Compare the three**

| Feature            | unique_ptr       | shared_ptr       | weak_ptr              |
| ------------------ | ---------------- | ---------------- | --------------------- |
| Ownership          | Exclusive        | Shared           | Non-owning            |
| Multiple owners    | No               | Yes              | Doesn't own           |
| Automatic cleanup  | Yes              | Yes              | No ownership          |
| Reference counting | No               | Yes              | No increase           |
| Main purpose       | Single ownership | Shared ownership | Observe shared object |

My recommendation: Master `unique_ptr` first, then `shared_ptr`, and finally `weak_ptr`.

## **7. Your practical learning projects**

Don't just watch tutorials. Write code for each concept.

**Project progression**

Beginner

**Project 1 — Dynamic Memory Playground**

Practice:

- Allocate integers and arrays.
- Print addresses.
- Allocate and release memory.
- Observe object lifetime.

Intermediate

**Project 2 — Resource Manager**

Practice:

- Create a Resource class.
- Implement constructor and destructor.
- Manage resources using RAII.
- Observe automatic cleanup.

Intermediate

**Project 3 — Smart Pointer Demonstration**

Practice:

- Implement `unique_ptr`.
- Transfer ownership using `std::move`.
- Share ownership using `shared_ptr`.
- Observe reference counting.
- Experiment with `weak_ptr`.

Advanced practice

**Project 4 — File Manager**

Practice:

- Open files.
- Read and write data.
- Use RAII for file management.
- Handle errors safely.

## **8. A suggested 10-day study schedule**

Assuming approximately 2 hours of focused study per day:

| Day | Topics                                           |
| --- | ------------------------------------------------ |
| 1   | Stack vs Heap, memory basics                     |
| 2   | Object lifetime, scope, storage duration         |
| 3   | `new`, `delete`, arrays                          |
| 4   | Memory leaks, dangling pointers, double deletion |
| 5   | RAII fundamentals                                |
| 6   | Constructors, destructors, ownership             |
| 7   | `unique_ptr`                                     |
| 8   | `shared_ptr` and `weak_ptr`                      |
| 9   | Ownership transfer and practical exercises       |
| 10  | Build a Resource Manager                         |

Your roadmap also places copy/move semantics after memory management, so don't feel pressured to master all move semantics now. Learn enough `std::move` to understand ownership transfer, then study it deeply in the next phase.&#x20;

Pasted text.txt



## **9. Recommended learning resources**

These are excellent references for this phase:

- LearnCpp — [LearnCpp](https://www.learncpp.com/?utm_source=chatgpt.com). Follow its chapters on dynamic allocation, object lifetime, and smart pointers.
- cppreference — [C++ memory library reference](https://en.cppreference.com/w/cpp/memory?utm_source=chatgpt.com).
- C++ Core Guidelines — [Official guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines?utm_source=chatgpt.com). Particularly the resource-management guidelines.

## **10. Test your understanding**

Before starting the practical projects, try these questions.

**Memory & RAII quiz**

0/5 answered

**1. What happens to an automatic local object when it goes out of scope?**

It stays in memory forever

Its destructor is automatically called

It must be deleted manually

**2. What is the primary purpose of RAII?**

Make programs execute faster

Manage resources through object lifetime

Allocate memory only on the stack

**3. Which smart pointer provides exclusive ownership?**

shared_ptr

weak_ptr

unique_ptr

**4. What causes a memory leak?**

Losing access to allocated memory without releasing it

Using nullptr

Declaring a local integer

**5. Does weak_ptr increase the shared ownership reference count?**

Yes

No

Check answers

**My final advice:** Don't rush this phase. Memory management and RAII are fundamental to understanding how C++ works internally. They will also help you understand Unreal Engine's object lifecycle and its own memory-management system later.

Your first task: Start with **Stack vs Heap and Object Lifetime**. Write small programs, run them, observe their output, and explain what happens to each object.