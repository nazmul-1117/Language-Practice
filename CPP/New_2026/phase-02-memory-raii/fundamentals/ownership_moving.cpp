
#include <iostream>
#include <print>
#include <string>
#include <utility>

class Assets {
private:
    std::string path;
    int bytes;

public:
    explicit Assets(std::string path, int bytes)
        : path(std::move(path)), bytes(bytes) {
        std::println("[Constructor] Object created");
    }

    ~Assets() {
        std::println("[Destructor] Object destroyed");
    }

    // Copy operations disabled
    Assets(const Assets&) = delete;
    Assets& operator=(const Assets&) = delete;

    // Move operations enabled
    Assets(Assets&&) = default;
    Assets& operator=(Assets&&) = default;

    void printData() const {
        std::println("Path = {}\nSize = {} bytes", path, bytes);
        std::println("----------------------------");
    }
};

int main() {
    Assets as1("C:/Users/tabhai", 2048);
    Assets as2("C:/Users/umidigi", 1024);

    // Move constructor
    Assets as3 = std::move(as1);

    std::println("\n--- Object Data ---");

    as1.printData();
    as2.printData();
    as3.printData();

    // Move assignment
    as2 = std::move(as3);

    std::println("\n--- After Move Assignment ---");

    as2.printData();

    return 0;
}
