#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

static wchar_t root[32768];
static wchar_t python[32768];
static wchar_t command[65536];

static int error(const wchar_t *message) {
    MessageBoxW(NULL, message, L"OOH Intelligence", MB_OK | MB_ICONERROR);
    return 1;
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR args, int show) {
    DWORD length = GetModuleFileNameW(NULL, root, ARRAYSIZE(root));
    if (length == 0 || length >= ARRAYSIZE(root) - 70) {
        return error(L"Move the extracted app folder to a shorter local path and try again.");
    }
    wchar_t *slash = wcsrchr(root, L'\\');
    if (!slash) return error(L"Could not locate the extracted app folder.");
    *slash = 0;
    if (swprintf(python, ARRAYSIZE(python), L"%ls\\Files\\Runtime\\pythonw.exe", root) < 0 ||
        swprintf(command, ARRAYSIZE(command), L"\"%ls\" \"%ls\\Files\\start_app.py\"", python, root) < 0) {
        return error(L"Could not prepare the launch paths.");
    }
    STARTUPINFOW startup = {0};
    PROCESS_INFORMATION process = {0};
    startup.cb = sizeof(startup);
    if (!CreateProcessW(python, command, NULL, NULL, FALSE, 0, NULL, root, &startup, &process)) {
        return error(L"Could not start the bundled Python runtime. Extract the entire ZIP and keep Files beside App.exe.");
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return 0;
}
