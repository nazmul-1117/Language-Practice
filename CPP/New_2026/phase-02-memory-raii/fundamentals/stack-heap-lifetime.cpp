#include <iostream>

class StackHeapLifetime
{
private:
    int x;
    int y;
    int* z;

public:
    StackHeapLifetime(int x, int y, int z);
    ~StackHeapLifetime();

    int sum() const;
};

StackHeapLifetime::StackHeapLifetime(int x, int y, int z)
    : x(x), y(y), z(new int(z))
{
}

StackHeapLifetime::~StackHeapLifetime()
{
    delete z;
    z = nullptr;
    std::cout << "Destructor ran and freed heap int for object at " << this << '\n';
}

int StackHeapLifetime::sum() const
{
    return x + y + (*z);
}

int main()
{
    StackHeapLifetime s(1, 2, 3);
    std::cout << "Sum_1: " << s.sum() << '\n';
    std::cout << "sum_1 Memory address: " << &s << '\n';
    std::cout << "-------------------------------\n\n";

    {
        StackHeapLifetime s(10, 20, 30);
        std::cout << "Sum_2: " << s.sum() << '\n';
        std::cout << "sum_2 Memory address: " << &s << '\n';
        std::cout << "-------------------------------\n\n";

        {
            StackHeapLifetime s(100, 200, 300);
            std::cout << "Sum_3: " << s.sum() << '\n';
            std::cout << "sum_3 Memory address: " << &s << '\n';
            std::cout << "-------------------------------\n\n";
        }
    }

    std::cout << "Inner-scoped objects have been destroyed; outer s is still alive\n";

    // Heap allocation of a class object
    StackHeapLifetime* s2 = new StackHeapLifetime(5, 15, 25);
    std::cout << "Sum_4: " << s2->sum() << '\n';
    std::cout << "Sum_4 Memory address: " << s2 << '\n';
    std::cout << "-------------------------------\n\n";

    // Heap allocation of an array (uninitialized elements until written)
    int* arr = new int[10];
    std::cout << "Array memory allocation at: " << arr << '\n';

    delete s2;
    s2 = nullptr;

    delete[] arr;
    arr = nullptr;
    std::cout << "Array pointer after delete: " << arr << '\n';

    return 0;
}