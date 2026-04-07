#include <stdint.h>

// Forward declaration
extern "C" void Reset_Handler(void);

// Stack (just dummy)
uint32_t stack[256];

// Vector table
__attribute__((section(".isr_vector")))
void (* const vector_table[])(void) = {
    (void (*)(void))((uint32_t)stack + sizeof(stack)), // Initial SP
    Reset_Handler                                      // Reset Handler
};

// Main function
extern "C" void Reset_Handler(void) {
    while (1) {
        // Simple delay loop
        for (volatile int i = 0; i < 1000000; i++);
    }
}