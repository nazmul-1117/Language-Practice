#include <cstddef>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// Section 6A: Resource Manager (RAII + std::unique_ptr ownership)
// ---------------------------------------------------------------------------
class ManagedResource
{
private:
    std::string name_;
    int id_;

public:
    ManagedResource(std::string name, int id)
        : name_(std::move(name)), id_(id)
    {
        std::cout << "[Resource] Acquired '" << name_ << "' (id=" << id_ << ")\n";
    }

    ~ManagedResource()
    {
        std::cout << "[Resource] Released '" << name_ << "' (id=" << id_ << ")\n";
    }

    ManagedResource(const ManagedResource&) = delete;
    ManagedResource& operator=(const ManagedResource&) = delete;

    void use() const
    {
        std::cout << "[Resource] Using '" << name_ << "' (id=" << id_ << ")\n";
    }
};

class ResourceManager
{
private:
    std::vector<std::unique_ptr<ManagedResource>> resources_;

public:
    void addResource(std::string name, int id)
    {
        resources_.push_back(std::make_unique<ManagedResource>(std::move(name), id));
    }

    // Transfer an external unique_ptr into the manager
    void adoptResource(std::unique_ptr<ManagedResource> res)
    {
        if (!res)
        {
            throw std::invalid_argument("Cannot adopt null resource");
        }
        resources_.push_back(std::move(res));
    }

    void useAll() const
    {
        for (const auto& res : resources_)
        {
            res->use();
        }
    }

    std::size_t count() const
    {
        return resources_.size();
    }
};

// ---------------------------------------------------------------------------
// Section 6B: File Manager (RAII wrapper around std::fstream)
// ---------------------------------------------------------------------------
class FileManager
{
private:
    std::string path_;
    std::fstream stream_;

public:
    FileManager(std::string path, std::ios::openmode mode)
        : path_(std::move(path)), stream_(path_, mode)
    {
        if (!stream_.is_open())
        {
            throw std::runtime_error("FileManager failed to open: " + path_);
        }
        std::cout << "[FileManager] Opened '" << path_ << "'\n";
    }

    ~FileManager()
    {
        if (stream_.is_open())
        {
            stream_.close();
            std::cout << "[FileManager] Closed '" << path_ << "'\n";
        }
    }

    // Non-copyable; movable so ownership can transfer safely
    FileManager(const FileManager&) = delete;
    FileManager& operator=(const FileManager&) = delete;
    FileManager(FileManager&&) noexcept = default;
    FileManager& operator=(FileManager&&) noexcept = default;

    void writeLine(const std::string& line)
    {
        if (!stream_.is_open())
        {
            throw std::runtime_error("FileManager stream is closed");
        }
        stream_ << line << '\n';
    }

    std::string readAll()
    {
        stream_.clear();
        stream_.seekg(0, std::ios::beg);

        std::string content;
        std::string line;
        while (std::getline(stream_, line))
        {
            content += line + '\n';
        }
        return content;
    }
};

// ---------------------------------------------------------------------------
// Section 6C: Dynamic Array Manager (std::unique_ptr<T[]> + bounds check)
// ---------------------------------------------------------------------------
class DynamicArrayManager
{
private:
    std::size_t size_ = 0;
    std::unique_ptr<int[]> data_;

public:
    explicit DynamicArrayManager(std::size_t size)
        : size_(size), data_(std::make_unique<int[]>(size))
    {
        for (std::size_t i = 0; i < size_; ++i)
        {
            data_[i] = 0;
        }
        std::cout << "[ArrayManager] Allocated array of size " << size_ << '\n';
    }

    ~DynamicArrayManager()
    {
        std::cout << "[ArrayManager] Releasing array of size " << size_ << '\n';
    }

    DynamicArrayManager(const DynamicArrayManager&) = delete;
    DynamicArrayManager& operator=(const DynamicArrayManager&) = delete;
    DynamicArrayManager(DynamicArrayManager&&) noexcept = default;
    DynamicArrayManager& operator=(DynamicArrayManager&&) noexcept = default;

    int& at(std::size_t index)
    {
        if (index >= size_)
        {
            throw std::out_of_range("DynamicArrayManager index out of bounds");
        }
        return data_[index];
    }

    int at(std::size_t index) const
    {
        if (index >= size_)
        {
            throw std::out_of_range("DynamicArrayManager index out of bounds");
        }
        return data_[index];
    }

    std::size_t size() const
    {
        return size_;
    }
};

// ---------------------------------------------------------------------------
// Section 5: unique_ptr, shared_ptr, weak_ptr & ownership transfer
// ---------------------------------------------------------------------------
void demoSmartPointers()
{
    std::cout << "\n--- 5A: std::unique_ptr & Ownership Transfer ---\n";
    std::unique_ptr<int> u1 = std::make_unique<int>(250);
    std::cout << "u1 value: " << *u1 << " (ptr=" << u1.get() << ")\n";

    // std::unique_ptr cannot be copied; use std::move to transfer ownership
    std::unique_ptr<int> u2 = std::move(u1);
    std::cout << "After std::move(u1) -> u2:\n";
    std::cout << "  u1 is " << (u1 ? "non-null" : "nullptr") << '\n';
    std::cout << "  u2 value: " << *u2 << " (ptr=" << u2.get() << ")\n";

    std::cout << "\n--- 5B: std::shared_ptr & Reference Counting ---\n";
    std::shared_ptr<std::string> s1 = std::make_shared<std::string>("SharedPacketBuffer");
    std::cout << "s1 use_count: " << s1.use_count() << '\n';

    {
        std::shared_ptr<std::string> s2 = s1;
        std::cout << "Inside block (s1 + s2) use_count: " << s1.use_count() << '\n';
        std::cout << "s2 points to: " << *s2 << '\n';
    } // s2 goes out of scope here; count drops back to 1

    std::cout << "After s2 scope exit, s1 use_count: " << s1.use_count() << '\n';

    std::cout << "\n--- 5C: std::weak_ptr (Non-Owning Observer) ---\n";
    std::weak_ptr<std::string> weakObs = s1;
    std::cout << "weak_ptr attached; s1 use_count is STILL: " << s1.use_count() << '\n';

    if (auto locked = weakObs.lock())
    {
        std::cout << "Observed live object via lock(): " << *locked << '\n';
    }

    // Release the last owning shared_ptr
    s1.reset();
    std::cout << "After s1.reset(), expired(): " << (weakObs.expired() ? "true" : "false") << '\n';

    if (auto lockedAfterReset = weakObs.lock())
    {
        std::cout << "Unexpectedly alive: " << *lockedAfterReset << '\n';
    }
    else
    {
        std::cout << "lock() returned empty shared_ptr because object was destroyed.\n";
    }
}

void demoManagers()
{
    std::cout << "\n--- 6A: ResourceManager ---\n";
    ResourceManager rm;
    rm.addResource("SocketPool", 1);

    auto externalRes = std::make_unique<ManagedResource>("ConfigCache", 2);
    rm.adoptResource(std::move(externalRes));
    std::cout << "externalRes after adoptResource is "
              << (externalRes ? "non-null" : "nullptr") << '\n';
    rm.useAll();

    std::cout << "\n--- 6B: FileManager ---\n";
    {
        FileManager fm("practice_notes.txt", std::ios::in | std::ios::out | std::ios::trunc);
        fm.writeLine("First line via FileManager");
        fm.writeLine("Second line via FileManager");
        std::cout << "File contents:\n" << fm.readAll();
    } // FileManager closes file automatically here

    std::cout << "\n--- 6C: DynamicArrayManager ---\n";
    {
        DynamicArrayManager arr(5);
        for (std::size_t i = 0; i < arr.size(); ++i)
        {
            arr.at(i) = static_cast<int>((i + 1) * 10);
        }
        std::cout << "arr.at(2) = " << arr.at(2) << '\n';
    } // DynamicArrayManager frees std::unique_ptr<int[]> automatically here
}

int main()
{
    try
    {
        demoSmartPointers();
        demoManagers();
    }
    catch (const std::exception& ex)
    {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }

    std::cout << "\nAll done.\n";
    return 0;
}