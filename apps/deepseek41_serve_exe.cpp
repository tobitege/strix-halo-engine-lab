#include "deepseek41/serve_entry.hpp"

// strix-deepseek41-serve: the family's own binary is a thin wrapper over the shared entry.
int main(int argc, char** argv) { return strix::deepseek41::run_serve(argc, argv, nullptr); }
