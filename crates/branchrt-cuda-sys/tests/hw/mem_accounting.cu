// GB10 / CUDA 13.0 memory accounting experiment.
// Compares cudaMalloc vs cudaMallocManaged vs cuMemCreate+cuMemMap+cuMemSetAccess
// in isolated single-allocation runs so RSS, cgroup memory.current/stat,
// MemAvailable, and cudaMemGetInfo deltas are uncontaminated.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct Snapshot {
    long long mem_total_kb = -1;
    long long mem_available_kb = -1;
    long long mem_free_kb = -1;
    long long vm_size_kb = -1;
    long long vm_rss_kb = -1;
    long long rss_anon_kb = -1;
    long long rss_file_kb = -1;
    long long rss_shmem_kb = -1;
    long long vm_pin_kb = -1;
    long long vm_hwm_kb = -1;
    long long session_cg_current = -1;
    long long session_cg_peak = -1;
    long long session_cg_anon = -1;
    long long session_cg_file = -1;
    long long session_cg_kernel = -1;
    long long session_cg_shmem = -1;
    long long session_cg_slab = -1;
    long long user_cg_current = -1;
    size_t cuda_free = 0;
    size_t cuda_total = 0;
};

static long long read_single_ll(const std::string &path) {
    std::ifstream f(path);
    long long v = -1;
    if (f) f >> v;
    return v;
}

static long long parse_kv_file_kb(const std::string &path, const std::string &key) {
    std::ifstream f(path);
    std::string k;
    while (f >> k) {
        if (k == key) {
            long long v = -1;
            if (f >> v) return v;
            return -1;
        }
        std::string rest;
        std::getline(f, rest);
    }
    return -1;
}

static std::string get_session_cgroup_dir() {
    std::ifstream f("/proc/self/cgroup");
    std::string line;
    if (std::getline(f, line)) {
        auto pos = line.find("::");
        if (pos != std::string::npos) {
            return std::string("/sys/fs/cgroup") + line.substr(pos + 2);
        }
    }
    return "";
}

static Snapshot capture(const std::string &cg_dir, bool query_cuda) {
    Snapshot s;
    s.mem_total_kb = parse_kv_file_kb("/proc/meminfo", "MemTotal:");
    s.mem_available_kb = parse_kv_file_kb("/proc/meminfo", "MemAvailable:");
    s.mem_free_kb = parse_kv_file_kb("/proc/meminfo", "MemFree:");

    s.vm_size_kb = parse_kv_file_kb("/proc/self/status", "VmSize:");
    s.vm_rss_kb = parse_kv_file_kb("/proc/self/status", "VmRSS:");
    s.rss_anon_kb = parse_kv_file_kb("/proc/self/status", "RssAnon:");
    s.rss_file_kb = parse_kv_file_kb("/proc/self/status", "RssFile:");
    s.rss_shmem_kb = parse_kv_file_kb("/proc/self/status", "RssShmem:");
    s.vm_pin_kb = parse_kv_file_kb("/proc/self/status", "VmPin:");
    s.vm_hwm_kb = parse_kv_file_kb("/proc/self/status", "VmHWM:");

    if (!cg_dir.empty()) {
        s.session_cg_current = read_single_ll(cg_dir + "/memory.current");
        s.session_cg_peak = read_single_ll(cg_dir + "/memory.peak");
        std::string stat_path = cg_dir + "/memory.stat";
        s.session_cg_anon = parse_kv_file_kb(stat_path, "anon");
        s.session_cg_file = parse_kv_file_kb(stat_path, "file");
        s.session_cg_kernel = parse_kv_file_kb(stat_path, "kernel");
        s.session_cg_shmem = parse_kv_file_kb(stat_path, "shmem");
        s.session_cg_slab = parse_kv_file_kb(stat_path, "slab");
    }
    s.user_cg_current = read_single_ll("/sys/fs/cgroup/user.slice/user-1000.slice/memory.current");

    if (query_cuda) {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            s.cuda_free = fr;
            s.cuda_total = tot;
        }
    }
    return s;
}

static void print_snapshot_json(const char *phase, const Snapshot &s, bool trailing_comma) {
    printf(
        "    {\"phase\":\"%s\",\"mem_available_kb\":%lld,\"mem_free_kb\":%lld,"
        "\"vm_size_kb\":%lld,\"vm_rss_kb\":%lld,\"rss_anon_kb\":%lld,"
        "\"rss_file_kb\":%lld,\"rss_shmem_kb\":%lld,\"vm_pin_kb\":%lld,"
        "\"vm_hwm_kb\":%lld,\"session_cg_current\":%lld,\"session_cg_peak\":%lld,"
        "\"session_cg_anon\":%lld,\"session_cg_file\":%lld,\"session_cg_kernel\":%lld,"
        "\"session_cg_shmem\":%lld,\"session_cg_slab\":%lld,"
        "\"user_cg_current\":%lld,\"cuda_free\":%llu,\"cuda_total\":%llu}%s\n",
        phase,
        s.mem_available_kb, s.mem_free_kb,
        s.vm_size_kb, s.vm_rss_kb, s.rss_anon_kb,
        s.rss_file_kb, s.rss_shmem_kb, s.vm_pin_kb, s.vm_hwm_kb,
        s.session_cg_current, s.session_cg_peak,
        s.session_cg_anon, s.session_cg_file, s.session_cg_kernel,
        s.session_cg_shmem, s.session_cg_slab,
        s.user_cg_current,
        static_cast<unsigned long long>(s.cuda_free),
        static_cast<unsigned long long>(s.cuda_total),
        trailing_comma ? "," : "");
}

__global__ void touch_pages_kernel(uint32_t *buf, size_t count_u32, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = idx; i < count_u32; i += stride) {
        // Touch every 4 KiB page (1024 uint32s) and write a unique word.
        if ((i & 1023) == 0) {
            buf[i] = seed ^ static_cast<uint32_t>(i);
        }
    }
}

static void die_rt(const char *op, cudaError_t e) {
    fprintf(stderr, "FATAL runtime error in %s: %s (%d)\n", op, cudaGetErrorString(e), (int)e);
    exit(2);
}

static void die_cu(const char *op, CUresult e) {
    const char *s = nullptr;
    cuGetErrorString(e, &s);
    fprintf(stderr, "FATAL driver error in %s: %s (%d)\n", op, s ? s : "unknown", (int)e);
    exit(2);
}

int main(int argc, char **argv) {
    std::string mode = "managed";
    size_t mb = 256;
    bool read_mostly = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--mode=", 0) == 0) mode = a.substr(7);
        else if (a.rfind("--mb=", 0) == 0) mb = std::strtoull(a.c_str() + 5, nullptr, 10);
        else if (a == "--read-mostly") read_mostly = true;
    }

    if (mb > 1024) {
        fprintf(stderr, "Refusing allocation > 1024 MiB for safety\n");
        return 3;
    }

    long long avail_kb = parse_kv_file_kb("/proc/meminfo", "MemAvailable:");
    if (avail_kb < 25LL * 1024 * 1024) {
        fprintf(stderr, "Refusing GPU run: MemAvailable=%lld kB < 25 GiB\n", avail_kb);
        return 4;
    }

    size_t bytes = mb * 1024ULL * 1024ULL;
    std::string cg_dir = get_session_cgroup_dir();
    Snapshot s_before_init = capture(cg_dir, false);

    CUresult cr = cuInit(0);
    if (cr != CUDA_SUCCESS) die_cu("cuInit", cr);
    cudaError_t rt = cudaSetDevice(0);
    if (rt != cudaSuccess) die_rt("cudaSetDevice", rt);
    rt = cudaFree(nullptr);
    if (rt != cudaSuccess) die_rt("cudaFree(nullptr)", rt);

    int integrated = 0, vmm_ok = 0, concurrent = 0;
    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0);
    cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, 0);
    CUdevice cudev = 0;
    cuDeviceGet(&cudev, 0);
    cuDeviceGetAttribute(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cudev);

    Snapshot s_after_init = capture(cg_dir, true);

    void *ptr = nullptr;
    CUdeviceptr vmm_va = 0;
    CUmemGenericAllocationHandle vmm_handle = 0;
    size_t alloc_bytes = bytes;

    if (mode == "malloc") {
        rt = cudaMalloc(&ptr, alloc_bytes);
        if (rt != cudaSuccess) die_rt("cudaMalloc", rt);
    } else if (mode == "managed") {
        rt = cudaMallocManaged(&ptr, alloc_bytes, cudaMemAttachGlobal);
        if (rt != cudaSuccess) die_rt("cudaMallocManaged", rt);
        if (read_mostly) {
            cudaMemLocation loc{};
            loc.type = cudaMemLocationTypeDevice;
            loc.id = 0;
            rt = cudaMemAdvise(ptr, alloc_bytes, cudaMemAdviseSetReadMostly, loc);
            if (rt != cudaSuccess) die_rt("cudaMemAdvise", rt);
        }
    } else if (mode == "vmm") {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
        size_t gran = 0;
        cr = cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (cr != CUDA_SUCCESS) die_cu("cuMemGetAllocationGranularity", cr);
        alloc_bytes = ((bytes + gran - 1) / gran) * gran;
        cr = cuMemAddressReserve(&vmm_va, alloc_bytes, gran, 0, 0);
        if (cr != CUDA_SUCCESS) die_cu("cuMemAddressReserve", cr);
        cr = cuMemCreate(&vmm_handle, alloc_bytes, &prop, 0);
        if (cr != CUDA_SUCCESS) die_cu("cuMemCreate", cr);
        cr = cuMemMap(vmm_va, alloc_bytes, 0, vmm_handle, 0);
        if (cr != CUDA_SUCCESS) die_cu("cuMemMap", cr);
        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = 0;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        cr = cuMemSetAccess(vmm_va, alloc_bytes, &desc, 1);
        if (cr != CUDA_SUCCESS) die_cu("cuMemSetAccess", cr);
        ptr = reinterpret_cast<void *>(vmm_va);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 5;
    }

    Snapshot s_after_alloc = capture(cg_dir, true);

    // Touch every 4 KiB page from GPU kernel.
    size_t count_u32 = alloc_bytes / sizeof(uint32_t);
    touch_pages_kernel<<<256, 256>>>(reinterpret_cast<uint32_t *>(ptr), count_u32, 0x5A5A1234u);
    rt = cudaDeviceSynchronize();
    if (rt != cudaSuccess) die_rt("cudaDeviceSynchronize(gpu_touch)", rt);
    Snapshot s_after_gpu_touch = capture(cg_dir, true);

    // Full memset on GPU (guarantees every physical page is committed if lazy).
    rt = cudaMemset(ptr, 0x42, alloc_bytes);
    if (rt != cudaSuccess) die_rt("cudaMemset", rt);
    rt = cudaDeviceSynchronize();
    if (rt != cudaSuccess) die_rt("cudaDeviceSynchronize(memset)", rt);
    Snapshot s_after_gpu_memset = capture(cg_dir, true);

    bool did_cpu_touch = false;
    Snapshot s_after_cpu_touch = s_after_gpu_memset;
    if (mode == "managed") {
        // Touch every 4 KiB page from CPU to force host page-table / migration check.
        volatile uint8_t *bytes_p = reinterpret_cast<volatile uint8_t *>(ptr);
        for (size_t off = 0; off < alloc_bytes; off += 4096) {
            bytes_p[off] = static_cast<uint8_t>(bytes_p[off] ^ 0x01);
        }
        did_cpu_touch = true;
        s_after_cpu_touch = capture(cg_dir, true);
    }

    if (mode == "malloc" || mode == "managed") {
        rt = cudaFree(ptr);
        if (rt != cudaSuccess) die_rt("cudaFree", rt);
    } else if (mode == "vmm") {
        cr = cuMemUnmap(vmm_va, alloc_bytes);
        if (cr != CUDA_SUCCESS) die_cu("cuMemUnmap", cr);
        cr = cuMemRelease(vmm_handle);
        if (cr != CUDA_SUCCESS) die_cu("cuMemRelease", cr);
        cr = cuMemAddressFree(vmm_va, alloc_bytes);
        if (cr != CUDA_SUCCESS) die_cu("cuMemAddressFree", cr);
    }
    rt = cudaDeviceSynchronize();
    if (rt != cudaSuccess) die_rt("cudaDeviceSynchronize(free)", rt);
    Snapshot s_after_free = capture(cg_dir, true);

    printf("{\n");
    printf("  \"mode\": \"%s\",\n", mode.c_str());
    printf("  \"requested_mb\": %zu,\n", mb);
    printf("  \"alloc_bytes\": %zu,\n", alloc_bytes);
    printf("  \"read_mostly\": %s,\n", read_mostly ? "true" : "false");
    printf("  \"did_cpu_touch\": %s,\n", did_cpu_touch ? "true" : "false");
    printf("  \"device_attrs\": {\"integrated\":%d,\"concurrent_managed_access\":%d,\"vmm_supported\":%d},\n",
           integrated, concurrent, vmm_ok);
    printf("  \"session_cgroup\": \"%s\",\n", cg_dir.c_str());
    printf("  \"snapshots\": [\n");
    print_snapshot_json("before_init", s_before_init, true);
    print_snapshot_json("after_init", s_after_init, true);
    print_snapshot_json("after_alloc_untouched", s_after_alloc, true);
    print_snapshot_json("after_gpu_page_touch", s_after_gpu_touch, true);
    print_snapshot_json("after_gpu_memset", s_after_gpu_memset, true);
    if (did_cpu_touch) {
        print_snapshot_json("after_cpu_page_touch", s_after_cpu_touch, true);
    }
    print_snapshot_json("after_free", s_after_free, false);
    printf("  ]\n");
    printf("}\n");
    return 0;
}
