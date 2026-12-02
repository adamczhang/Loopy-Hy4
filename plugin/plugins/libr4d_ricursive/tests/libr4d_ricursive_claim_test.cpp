/* libr4d_ricursive_claim_test.cpp -- verify ABI 46 kernel plugin exports for libr4d_ricursive.so via dlopen. */
#include <rad_abi.h>
#include <rad_abi_layout.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>

namespace {

int FAILS = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void claims(const std::string& so) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto lay_fn = reinterpret_cast<uint64_t (*)()>(dlsym(h, "rad_plugin_abi_layout"));
    const auto inf_fn = reinterpret_cast<const RadPluginInfo* (*)()>(dlsym(h, "rad_plugin_info"));
    const auto opn_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_open"));
    const auto sc_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_schema_count"));
    const auto sa_fn  = reinterpret_cast<const RadOpSchema* (*)(int)>(dlsym(h, "rad_kernel_schema_at"));
    const auto kc_fn  = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka_fn  = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto con_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_concurrent"));
    const auto chn_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_chain"));
    const auto col_fn = reinterpret_cast<int (*)(int)>(dlsym(h, "rad_kernel_collective"));

    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == 46");
    check(lay_fn != nullptr && lay_fn() == rad_abi_layout(), "rad_plugin_abi_layout matches host");
    const RadPluginInfo* info = inf_fn ? inf_fn() : nullptr;
    check(info != nullptr && info->kind == RAD_PLUGIN_KERNEL, "rad_plugin_info kind == RAD_PLUGIN_KERNEL");
    check(info != nullptr && info->name != nullptr &&
          std::strcmp(info->name, "libr4d_ricursive") == 0, "rad_plugin_info name == libr4d_ricursive");
    check(opn_fn != nullptr, "rad_plugin_open present");
    if (opn_fn) {
        const int rc = opn_fn();
        check(rc == RAD_OK || rc == RAD_E_UNSUPPORTED, "rad_plugin_open returns RAD_OK or RAD_E_UNSUPPORTED");
    }
    check(sc_fn != nullptr && sc_fn() == 4, "rad_kernel_schema_count == 4");
    check(sa_fn != nullptr && sa_fn(0) != nullptr && sa_fn(3) != nullptr && sa_fn(4) == nullptr,
          "rad_kernel_schema_at bounds");
    check(kc_fn != nullptr && kc_fn() == 6, "rad_kernel_count == 6");
    if (ka_fn && kc_fn && kc_fn() == 6) {
        const RadKernelInfo* k0 = ka_fn(0);
        check(k0 != nullptr && k0->launch != nullptr && k0->scratch != nullptr,
              "kernel 0 launch and scratch present");
        if (k0 && k0->scratch) {
            check(k0->scratch(nullptr) == 4056064LL, "h128_gqa10 scratch == 4056064");
        }
    }
    check(con_fn != nullptr && con_fn(0) == 1 && con_fn(5) == 1 && con_fn(6) == 0,
          "rad_kernel_concurrent");
    check(chn_fn != nullptr && chn_fn(0) == 2 && chn_fn(5) == 2 && chn_fn(6) == 0,
          "rad_kernel_chain == 2");
    check(col_fn != nullptr && col_fn(0) == 0, "rad_kernel_collective == 0");
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s libr4d_ricursive.so\n", argv[0]);
        return 2;
    }
    claims(argv[1]);
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
