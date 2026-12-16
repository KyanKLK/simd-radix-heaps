// Builds and runs first the parameter tests and then the time tests (each in its own folder).
// Build and run (from Experiment/speedTests/):
//   g++ -std=c++20 runBothTests.cpp -o runBothTests
//   ./runBothTests

#include <cstdlib>

int main() {
    if (std::system("cd parameterTests && g++ -std=c++20 -O3 -mavx2 -DNDEBUG parameterTests.cpp -o parameterTests && ./parameterTests") != 0) return 1;
    if (std::system("cd timeTests && g++ -std=c++20 -O3 -mavx2 -DNDEBUG timeTests.cpp -o timeTests && ./timeTests") != 0) return 1;
    return 0;
}
