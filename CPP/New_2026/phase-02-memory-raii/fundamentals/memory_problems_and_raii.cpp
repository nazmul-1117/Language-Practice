#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

// Toggle only when intentionally testing undefined behavior (UB).
constexpr bool RUN_USE_AFTER_FREE = false;
constexpr bool RUN_DOUBLE_DELETE  = false;

// ---------------------------------------------------------------------------
// RAII Example: Scope-based file handle management
// ---------------------------------------------------------------------------
class FileHandle
{
private:
    std::FILE* file_ = nullptr;
    std::string path_;

public:
    explicit FileHandle(const std::string& path, const char* mode)
        : path_(path)
    {
        // Resource Acquisition Is Initialization (RAII)
        file_ = std::fopen(path.c_str(), mode);
        if (!file_)
        {
            throw std::runtime_error("Failed to open file: " + path);
        }
        std::cout << "[RAII] Acquired file handle for '" << path_ << "'\n";
    }

    ~FileHandle()
    {
        // Guaranteed cleanup when leaving scope (normal return or exception)
        if (file_ != nullptr)
        {
            std::fclose(file_);
            file_ = nullptr;
            std::cout << "[RAII] Released file handle for '" << path_ << "'\n";
        }
    }

    // Disable copying until you learn copy/move semantics (avoids double close)
    FileHandle(const FileHandle&) = delete;
    FileHandle& operator=(const FileHandle&) = delete;

    void writeLine(const std::string& line)
    {
        if (!file_)
        {
            throw std::runtime_error("Attempted write to closed file");
        }
        std::fputs((line + "\n").c_str(), file_);
    }
};

// ---------------------------------------------------------------------------
// 1. Wild pointers & Null pointers
// ---------------------------------------------------------------------------
void demoWildAndNullPointers()
{
    std::cout << "\n--- 1. Wild vs. Null Pointers ---\n";

    // BAD: Wild pointer — uninitialized pointer holds garbage address
    int* wildPtr;
    std::cout << "Wild pointer holds uninitialized address (do NOT dereference!)\n";

    // GOOD: Null pointer — explicitly points to nothing (nullptr)
    int* safePtr = nullptr;
    std::cout << "Null pointer value: " << safePtr << '\n';

    // Deleting nullptr is a safe no-op in C++
    delete safePtr;
    std::cout << "delete nullptr completed safely.\n";

    // Assign valid heap memory before use
    safePtr = new int(42);
    std::cout << "Allocated value: " << *safePtr << " at " << safePtr << '\n';

    delete safePtr;
    safePtr = nullptr; // Reset to nullptr after delete

    (void)wildPtr; // Silence unused warning for demo clarity
}

// ---------------------------------------------------------------------------
// 2. Dangling pointers & Use-after-free
// ---------------------------------------------------------------------------
void demoDanglingAndUseAfterFree()
{
    std::cout << "\n--- 2. Dangling Pointer & Use-After-Free ---\n";

    int* ptr = new int(99);
    std::cout << "Before delete: *ptr = " << *ptr << " (" << ptr << ")\n";

    delete ptr;
    // ptr is now a DANGLING pointer: still holds the old address,
    // even though the heap block has been returned to the allocator.
    std::cout << "After delete (dangling address): " << ptr << '\n';

    if constexpr (RUN_USE_AFTER_FREE)
    {
        // UNDEFINED BEHAVIOR: reading freed memory
        std::cout << "Use-after-free read: " << *ptr << '\n';
    }
    else
    {
        std::cout << "Skipped use-after-free read (set RUN_USE_AFTER_FREE = true to test UB).\n";
    }

    // Fix: nullify immediately so it isn't left dangling
    ptr = nullptr;
    std::cout << "After setting nullptr: " << ptr << '\n';
}

// ---------------------------------------------------------------------------
// 3. Double deletion
// ---------------------------------------------------------------------------
void demoDoubleDeletion()
{
    std::cout << "\n--- 3. Double Deletion ---\n";

    int* raw = new int(123);
    delete raw;

    if constexpr (RUN_DOUBLE_DELETE)
    {
        // UNDEFINED BEHAVIOR: freeing the same allocation twice
        delete raw;
    }
    else
    {
        std::cout << "Skipped second delete (set RUN_DOUBLE_DELETE = true to test UB).\n";
    }

    raw = nullptr;
}

// ---------------------------------------------------------------------------
// 4. RAII in action (including early exit / exception safety)
// ---------------------------------------------------------------------------
void demoRAII()
{
    std::cout << "\n--- 4. RAII Scope-Based Cleanup ---\n";

    try
    {
        {
            FileHandle log("raii_practice_log.txt", "w");
            log.writeLine("Line 1: Resource acquired in constructor.");
            log.writeLine("Line 2: Released automatically at '}' scope exit.");
        } // FileHandle destructor runs right here

        std::cout << "Inner scope exited; file is already closed.\n";

        // Demonstrate cleanup even when an exception unwinds the stack
        FileHandle errorFile("raii_exception_test.txt", "w");
        errorFile.writeLine("Written before simulated error.");
        throw std::runtime_error("Simulated error before function exit");
    }
    catch (const std::exception& ex)
    {
        std::cout << "Caught exception: " << ex.what() << '\n';
        std::cout << "errorFile destructor still ran during stack unwinding!\n";
    }
}

int main()
{
    demoWildAndNullPointers();
    demoDanglingAndUseAfterFree();
    demoDoubleDeletion();
    demoRAII();

    std::cout << "\nDone.\n";
    return 0;
}