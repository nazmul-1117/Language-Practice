# **C++&#x20;**`std::unique_ptr`**&#x20;– Complete Methods Guide**

`std::unique_ptr` is a smart pointer from the C++ Standard Library (`<memory>`) that provides **exclusive ownership of dynamically allocated memory**.

Its main responsibility is to automatically manage memory and prevent memory leaks.

```
#include <iostream>
#include <memory>
#include <print>
```

Before exploring its methods, remember:

- One `unique_ptr` owns an object at a time.
- You cannot copy a `unique_ptr`.
- You can move ownership using `std::move()`.
- When the owner is destroyed, the managed object is automatically destroyed.

## **1. Creating unique pointers**

There are several ways to create a `unique_ptr`.

### **A.&#x20;**`std::make_unique()`**&#x20;– Recommended**

```
std::unique_ptr<int> ptr = std::make_unique<int>(1117);
```

Creates an integer dynamically and returns a unique pointer owning it.

### **B. Direct construction**

```
std::unique_ptr<int> ptr(new int(1117));
```

This works, but `make_unique()` is generally safer and cleaner.

### **C. Empty unique pointer**

```
std::unique_ptr<int> ptr;
```

Creates an empty pointer.

### **D. Initialize with nullptr**

```
std::unique_ptr<int> ptr = nullptr;
```

Both C and D create an empty pointer.

## **2. All important&#x20;**`unique_ptr`**&#x20;member methods**

There are six main methods you should understand.

**1. get()**\
Returns the raw pointer without transferring ownership.

ptr.get()

**2. release()**\
Releases ownership and returns the raw pointer.

ptr.release()

**3. reset()**\
Destroys the currently managed object and optionally takes ownership of another pointer.

ptr.reset()

**4. swap()**\
Exchanges ownership between two unique pointers.

ptr1.swap(ptr2)

**5. get_deleter()**\
Returns the deleter associated with the unique pointer.

ptr.get_deleter()

**6. operator bool**\
Checks whether the pointer currently owns an object.

static_cast\<bool>(ptr)

### **1.&#x20;**`get()`**&#x20;– Get the raw pointer**

Returns the address of the managed object.

```
std::unique_ptr<int> ptr = std::make_unique<int>(1117);

int* raw = ptr.get();

std::println("Value: {}", *raw);
std::println("Address: {}", static_cast<const void*>(raw));
```

Important:

- Does not transfer ownership.
- Does not delete the object.
- The returned pointer is non-owning.
- Do not independently delete the returned pointer.

### **2.&#x20;**`release()`**&#x20;– Release ownership**

Releases ownership and returns the raw pointer.

```
std::unique_ptr<int> ptr = std::make_unique<int>(1117);

int* raw = ptr.release();

std::println("UP is null: {}", ptr == nullptr);
std::println("Value: {}", *raw);

delete raw;
```

After `release()`:

- `ptr` becomes empty.
- The object is NOT deleted.
- You become responsible for managing the raw pointer.



Use carefully

&#x20;Forgetting to delete or otherwise manage the released pointer can cause a memory leak.



### **3.&#x20;**`reset()`**&#x20;– Reset or replace ownership**

Destroys the currently managed object and optionally takes ownership of another raw pointer.

**A. Reset to empty**

```
std::unique_ptr<int> ptr = std::make_unique<int>(1117);

ptr.reset();

std::println("Empty: {}", ptr == nullptr);
```

**B. Replace the managed object**

```
std::unique_ptr<int> ptr = std::make_unique<int>(1117);

ptr.reset(new int(2222));

std::println("Value: {}", *ptr);
```

**C. Reset with nullptr**

```
ptr.reset(nullptr);
```

Important: `reset()` destroys the old object immediately, unless the pointer is already empty.

### **4.&#x20;**`swap()`**&#x20;– Exchange ownership**

Swaps the managed objects between two unique pointers.

```
std::unique_ptr<int> ptr1 = std::make_unique<int>(1117);
std::unique_ptr<int> ptr2 = std::make_unique<int>(2222);

ptr1.swap(ptr2);

std::println("PTR1: {}", *ptr1);
std::println("PTR2: {}", *ptr2);
```

Output:

```
PTR1: 2222
PTR2: 1117
```

You can also use:

```
std::swap(ptr1, ptr2);
```

### **5.&#x20;**`get_deleter()`**&#x20;– Get the deleter**

A deleter is responsible for destroying the managed resource.

Normally, `unique_ptr` uses `std::default_delete`.

```
std::unique_ptr<int> ptr = std::make_unique<int>(1117);

auto& deleter = ptr.get_deleter();
```

You can also create a custom deleter:

```
auto customDeleter = [](int* p) {
    std::println("Deleting resource...");
    delete p;
};

std::unique_ptr<int, decltype(customDeleter)> ptr(
    new int(1117),
    customDeleter
);
```

When `ptr` is destroyed, your custom deleter executes.

### **6.&#x20;**`operator bool`**&#x20;– Check ownership**

Checks whether the unique pointer is non-null.

```
std::unique_ptr<int> ptr = std::make_unique<int>(1117);

if (ptr) {
    std::println("Pointer owns an object");
}

ptr.reset();

if (!ptr) {
    std::println("Pointer is empty");
}
```

You can also write:

```
if (ptr != nullptr) {
    // Do something
}
```

## **3. Constructors and assignment operators**

These are not ordinary member methods, but they are essential parts of the `unique_ptr` interface.

| Operation           | Syntax                                    | Purpose                                          |
| ------------------- | ----------------------------------------- | ------------------------------------------------ |
| Default constructor | `std::unique_ptr<int> p;`                 | Creates empty pointer                            |
| Value construction  | `std::make_unique<int>(10)`               | Creates managed object                           |
| Move constructor    | `std::unique_ptr<int> p2(std::move(p1));` | Transfers ownership                              |
| Move assignment     | `p2 = std::move(p1);`                     | Transfers ownership, replacing previous resource |
| Null assignment     | `p = nullptr;`                            | Releases current object                          |
| Destructor          | Automatic                                 | Destroys managed object                          |

### **A. Move constructor**

```
auto ptr1 = std::make_unique<int>(1117);

auto ptr2 = std::move(ptr1);
```

Now `ptr2` owns the object.

### **B. Move assignment operator**

```
auto ptr1 = std::make_unique<int>(1117);
auto ptr2 = std::make_unique<int>(2222);

ptr2 = std::move(ptr1);
```

What happens?

1. The previous object owned by `ptr2` (2222) is destroyed.
2. Ownership of the object containing 1117 transfers to `ptr2`.
3. `ptr1` becomes empty.

### **C. Copy operations are deleted**

```
auto ptr1 = std::make_unique<int>(1117);

// auto ptr2 = ptr1;  // ERROR
```

You cannot copy a unique pointer because that would violate exclusive ownership.

## **4. Operators of&#x20;**`unique_ptr`

These operators are frequently used when working with smart pointers.

| Operator | Example                  | Purpose                 |
| -------- | ------------------------ | ----------------------- |
| `*`      | `*ptr`                   | Access stored value     |
| `->`     | `ptr->name`              | Access object's members |
| `=`      | `ptr2 = std::move(ptr1)` | Move assignment         |
| `bool`   | `if (ptr)`               | Check non-null          |
| `==`     | `ptr == nullptr`         | Check empty             |
| `!=`     | `ptr != nullptr`         | Check non-empty         |
| `[]`     | `arr[0]`                 | Access array element    |

### **Example:&#x20;**`operator->`

```
#include <iostream>
#include <memory>
#include <string>

struct Student {
    std::string name = "Nazmul";
    int id = 1117;
};

int main() {
    auto student = std::make_unique<Student>();

    std::cout << student->name << '\n';
    std::cout << student->id << '\n';
}
```

`student->name` is equivalent to `(*student).name`.

## **5. Unique pointers with arrays**

You can also use `unique_ptr` to manage dynamically allocated arrays.

```
std::unique_ptr<int[]> arr = std::make_unique<int[]>(5);

for (int i = 0; i < 5; i++) {
    arr[i] = (i + 1) * 10;
}

for (int i = 0; i < 5; i++) {
    std::println("{}", arr[i]);
}
```

Output:

```
10
20
30
40
50
```

Notice the difference:

| Single object          | Array                   |
| ---------------------- | ----------------------- |
| `unique_ptr<int>`      | `unique_ptr<int[]>`     |
| `make_unique<int>(10)` | `make_unique<int[]>(5)` |
| `*ptr`                 | `ptr[index]`            |
| `ptr->member`          | Not applicable          |
| `reset()`              | `reset()`               |
| `get()`                | `get()`                 |
| `release()`            | `release()`             |

Array specialization supports `operator[]`, but does not support `operator*` or `operator->`.

## **6. C++20 additional creation method**

There is another useful function:

### `std::make_unique_for_overwrite()`

Available since C++20.

```
auto ptr = std::make_unique_for_overwrite<int>();
```

Unlike `std::make_unique<int>()`, it does not value-initialize the integer. Its initial value is indeterminate.

For arrays:

```
auto arr = std::make_unique_for_overwrite<int[]>(100);
```

This is useful when you intend to initialize every element yourself before reading it.

## **7. Complete method cheat sheet**

Here is a consolidated reference for your C++ learning notes.

| Method / operation            | Category  | What it does                          |
| ----------------------------- | --------- | ------------------------------------- |
| `make_unique()`               | Creation  | Creates an object                     |
| `make_unique_for_overwrite()` | Creation  | Creates without value initialization  |
| `get()`                       | Observer  | Gets raw pointer                      |
| `get_deleter()`               | Observer  | Gets associated deleter               |
| `operator bool`               | Observer  | Checks whether non-null               |
| `release()`                   | Modifier  | Releases ownership                    |
| `reset()`                     | Modifier  | Destroys/replaces managed object      |
| `swap()`                      | Modifier  | Exchanges ownership                   |
| `std::move()`                 | Utility   | Enables ownership transfer            |
| `operator*`                   | Operator  | Dereferences pointer                  |
| `operator->`                  | Operator  | Accesses object members               |
| `operator[]`                  | Operator  | Accesses array elements               |
| `operator=`                   | Operator  | Move assignment                       |
| Destructor                    | Lifecycle | Automatically destroys managed object |

## **8. Practice: One complete program**

Try this program to understand the major methods together.

```

#include <iostream>
#include <memory>
#include <print>

int main() {

    std::println("===== UNIQUE POINTER METHODS =====");

    // 1. Creation
    auto ptr1 = std::make_unique<int>(1117);

    // 2. get()
    std::println("Value: {}", *ptr1);
    std::println("Address: {}", static_cast<const void*>(ptr1.get()));

    // 3. operator bool
    std::println("Is valid: {}", static_cast<bool>(ptr1));

    // 4. Move ownership
    auto ptr2 = std::move(ptr1);

    std::println("\nAfter move:");
    std::println("PTR1 empty: {}", ptr1 == nullptr);
    std::println("PTR2 value: {}", *ptr2);

    // 5. swap()
    auto ptr3 = std::make_unique<int>(2222);
    ptr2.swap(ptr3);

    std::println("\nAfter swap:");
    std::println("PTR2: {}", *ptr2);
    std::println("PTR3: {}", *ptr3);

    // 6. reset()
    ptr2.reset();

    std::println("\nAfter reset:");
    std::println("PTR2 empty: {}", ptr2 == nullptr);

    // 7. release()
    int* raw = ptr3.release();

    std::println("\nAfter release:");
    std::println("PTR3 empty: {}", ptr3 == nullptr);
    std::println("Raw pointer value: {}", *raw);

    // Manually manage released memory
    delete raw;

    std::println("\nAll operations completed!");

    return 0;
}

```

Compile with your current GCC 14.1.0:

```
g++ -std=c++23 -O2 -Wall -Wextra main.cpp -o main.exe -lstdc++exp
```

## **9. What should you learn next?**

I recommend studying smart pointers in this order:

1. `unique_ptr`

   Exclusive ownership, move semantics, custom deleters.

   Current topic
2. `shared_ptr`

   Shared ownership, reference counting, `use_count()`.
3. `weak_ptr`

   Non-owning references, circular reference problems, `lock()`.
4. **RAII**

   Resource Acquisition Is Initialization, constructors, destructors and exception safety.

**My advice:** Don't just memorize the methods. Understand the ownership lifecycle: creation → ownership → transfer → release/reset → destruction. That is the most important concept behind C++ smart pointers.
