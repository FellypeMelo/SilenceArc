#include "silence_arc/app_ui.h"
#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"
#include <d3d11.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <algorithm>
#include <filesystem>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dwmapi.lib")
#pragma comment(lib, "shell32.lib")

#define WM_TRAYICON (WM_USER + 1)
extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

namespace silence_arc::infra {

namespace {
constexpr ImVec4 kBg      = {0.043f, 0.055f, 0.078f, 1.00f}; // #0B0E14
constexpr ImVec4 kCard    = {0.071f, 0.090f, 0.133f, 1.00f}; // #121722
constexpr ImVec4 kInput   = {0.098f, 0.125f, 0.180f, 1.00f}; // #19202E
constexpr ImVec4 kBorder  = {0.200f, 0.270f, 0.390f, 0.45f};
constexpr ImVec4 kAccent  = {0.000f, 0.533f, 1.000f, 1.00f}; // #0088FF
constexpr ImVec4 kAccentH = {0.150f, 0.610f, 1.000f, 1.00f};
constexpr ImVec4 kGreen   = {0.122f, 0.820f, 0.478f, 1.00f}; // #1FD17A
constexpr ImVec4 kAmber   = {0.961f, 0.690f, 0.153f, 1.00f}; // #F5B027
constexpr ImVec4 kText    = {0.945f, 0.961f, 0.976f, 1.00f}; // #F1F5F9
constexpr ImVec4 kMuted   = {0.541f, 0.600f, 0.698f, 1.00f}; // #8A99B2

LRESULT WINAPI WndProc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    if (ImGui_ImplWin32_WndProcHandler(h, msg, wp, lp)) return true;
    auto* ui = reinterpret_cast<AppUI*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    if (msg == WM_SIZE && wp == SIZE_MINIMIZED && ui) { ui->ShowWindow(false); return 0; }
    if (msg == WM_SYSCOMMAND && (wp & 0xfff0) == SC_KEYMENU) return 0;
    if (msg == WM_TRAYICON && LOWORD(lp) == WM_LBUTTONUP && ui) ui->ShowWindow(true);
    else if (msg == WM_TRAYICON && LOWORD(lp) == WM_RBUTTONUP) {
        POINT pt; GetCursorPos(&pt); HMENU m = CreatePopupMenu();
        InsertMenuW(m, 0, MF_BYPOSITION | MF_STRING, 1002, L"Abrir SilenceArc");
        InsertMenuW(m, 1, MF_BYPOSITION | MF_STRING, 1003, L"Sair");
        SetForegroundWindow(h); TrackPopupMenu(m, TPM_BOTTOMALIGN | TPM_LEFTALIGN, pt.x, pt.y, 0, h, nullptr); DestroyMenu(m);
    } else if (msg == WM_COMMAND && LOWORD(wp) == 1003) ::PostQuitMessage(0);
    else if (msg == WM_COMMAND && LOWORD(wp) == 1002 && ui) ui->ShowWindow(true);
    else if (msg == WM_DESTROY) { ::PostQuitMessage(0); return 0; }
    return ::DefWindowProcW(h, msg, wp, lp);
}

void DrawStatusDot(ImVec4 col) {
    ImVec2 p = ImGui::GetCursorScreenPos();
    float r = 4.5f, cy = p.y + ImGui::GetTextLineHeight() * 0.5f;
    auto* dl = ImGui::GetWindowDrawList();
    dl->AddCircleFilled({p.x + r + 2.0f, cy}, r + 3.5f, ImGui::ColorConvertFloat4ToU32({col.x, col.y, col.z, 0.22f}));
    dl->AddCircleFilled({p.x + r + 2.0f, cy}, r, ImGui::ColorConvertFloat4ToU32(col));
    ImGui::Dummy({r * 2.0f + 7.0f, ImGui::GetTextLineHeight()});
}

bool ToggleSwitch(const char* id, bool* v) {
    ImVec2 p = ImGui::GetCursorScreenPos();
    const float h = 22.0f, w = 42.0f, r = h * 0.5f;
    ImGui::InvisibleButton(id, {w, h});
    bool clicked = ImGui::IsItemClicked();
    if (clicked) *v = !*v;
    auto* dl = ImGui::GetWindowDrawList();
    ImU32 bg = ImGui::ColorConvertFloat4ToU32(*v ? kGreen : ImVec4{0.20f, 0.24f, 0.32f, 1.0f});
    dl->AddRectFilled(p, {p.x + w, p.y + h}, bg, r);
    float cx = *v ? (p.x + w - r) : (p.x + r);
    dl->AddCircleFilled({cx, p.y + r}, r - 3.0f, IM_COL32(255, 255, 255, 255));
    return clicked;
}

void VoiceMeter(float level) {
    ImVec2 p = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x, h = 10.0f;
    auto* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p, {p.x + w, p.y + h}, ImGui::ColorConvertFloat4ToU32(kInput), 5.0f);
    float fw = std::clamp(level, 0.0f, 1.0f) * w;
    if (fw > 2.0f) {
        dl->PushClipRect(p, {p.x + fw, p.y + h}, true);
        dl->AddRectFilledMultiColor(p, {p.x + w, p.y + h},
            ImGui::ColorConvertFloat4ToU32(kAccent), ImGui::ColorConvertFloat4ToU32(kGreen),
            ImGui::ColorConvertFloat4ToU32(kGreen), ImGui::ColorConvertFloat4ToU32(kAccent));
        dl->PopClipRect();
    }
    ImGui::Dummy({w, h});
}

void ComboDev(const char* lbl, int& sel, const std::vector<AudioDevice>& devs) {
    const char* cur = (sel >= 0 && sel < static_cast<int>(devs.size())) ? devs[sel].name.c_str() : "Escolher dispositivo...";
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::BeginCombo(lbl, cur)) {
        for (int i = 0; i < static_cast<int>(devs.size()); ++i)
            if (ImGui::Selectable(devs[i].name.c_str(), sel == i)) sel = i;
        ImGui::EndCombo();
    }
}

void LabeledSlider(const char* id, const char* title, const char* value_txt, float* val, float mn, float mx) {
    ImGui::TextColored(kText, "%s", title);
    float tw = ImGui::CalcTextSize(value_txt).x;
    ImGui::SameLine(ImGui::GetContentRegionAvail().x + ImGui::GetCursorPosX() - tw);
    ImGui::TextColored(kAccent, "%s", value_txt);
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::SliderFloat(id, val, mn, mx, "");
}

void ToggleRow(const char* id, const char* title, const char* hint, bool* v, ImFont* sub_font) {
    float row_start = ImGui::GetCursorPosX();
    float avail = ImGui::GetContentRegionAvail().x;
    ImGui::BeginGroup();
    ImGui::TextColored(kText, "%s", title);
    if (hint && hint[0]) {
        if (sub_font) ImGui::PushFont(sub_font);
        ImGui::TextColored(kMuted, "%s", hint);
        if (sub_font) ImGui::PopFont();
    }
    ImGui::EndGroup();
    ImGui::SameLine(row_start + avail - 42.0f);
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (hint && hint[0] ? 6.0f : -1.0f));
    ToggleSwitch(id, v);
}
} // namespace

AppUI::AppUI() = default;
AppUI::~AppUI() { Shutdown(); }

bool AppUI::Init(const std::string& title, int w, int h) {
    if (init_) return true;
    w_ = w; h_ = h;
    ImGui_ImplWin32_EnableDpiAwareness();
    WNDCLASSEXW wc{sizeof(wc), CS_CLASSDC, WndProc, 0, 0, GetModuleHandleW(nullptr), nullptr, nullptr, nullptr, nullptr, L"SilenceArcUI", nullptr};
    ::RegisterClassExW(&wc);
    std::wstring wt(title.begin(), title.end());
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    hwnd_ = ::CreateWindowW(wc.lpszClassName, wt.c_str(), style, 120, 90, w_, h_, nullptr, nullptr, wc.hInstance, nullptr);
    if (!hwnd_) return false;
    BOOL dark = TRUE;
    COLORREF cap = RGB(11, 14, 20);
    DwmSetWindowAttribute(static_cast<HWND>(hwnd_), 20, &dark, sizeof(dark));
    DwmSetWindowAttribute(static_cast<HWND>(hwnd_), 35, &cap, sizeof(cap));
    SetWindowLongPtrW(static_cast<HWND>(hwnd_), GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
    if (!CreateD3D()) { CleanupD3D(); ::UnregisterClassW(wc.lpszClassName, wc.hInstance); return false; }
    ::ShowWindow(static_cast<HWND>(hwnd_), state_.start_minimized ? SW_HIDE : SW_SHOWDEFAULT);
    ::UpdateWindow(static_cast<HWND>(hwnd_));

    IMGUI_CHECKVERSION(); ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    const char* f_reg = "C:\\Windows\\Fonts\\segoeui.ttf";
    const char* f_sb  = "C:\\Windows\\Fonts\\seguisb.ttf";
    if (std::filesystem::exists(f_reg)) {
        io.Fonts->AddFontFromFileTTF(f_reg, 16.0f, nullptr, io.Fonts->GetGlyphRangesDefault());
        font_title_ = io.Fonts->AddFontFromFileTTF(std::filesystem::exists(f_sb) ? f_sb : f_reg, 23.0f, nullptr, io.Fonts->GetGlyphRangesDefault());
        font_sub_   = io.Fonts->AddFontFromFileTTF(f_reg, 13.5f, nullptr, io.Fonts->GetGlyphRangesDefault());
    }

    auto& st = ImGui::GetStyle(); auto* c = st.Colors;
    st.WindowPadding = {20, 18}; st.FramePadding = {11, 7}; st.ItemSpacing = {10, 8};
    st.ChildRounding = 12.0f; st.FrameRounding = 8.0f; st.GrabRounding = 8.0f; st.PopupRounding = 8.0f;
    st.ChildBorderSize = 1.0f; st.WindowBorderSize = 0.0f; st.GrabMinSize = 14.0f;
    c[ImGuiCol_WindowBg] = kBg; c[ImGuiCol_ChildBg] = kCard; c[ImGuiCol_PopupBg] = kCard;
    c[ImGuiCol_Border] = kBorder; c[ImGuiCol_FrameBg] = kInput;
    c[ImGuiCol_FrameBgHovered] = {0.14f, 0.18f, 0.25f, 1.0f}; c[ImGuiCol_FrameBgActive] = {0.16f, 0.21f, 0.30f, 1.0f};
    c[ImGuiCol_SliderGrab] = kAccent; c[ImGuiCol_SliderGrabActive] = kAccentH;
    c[ImGuiCol_Button] = kAccent; c[ImGuiCol_ButtonHovered] = kAccentH; c[ImGuiCol_ButtonActive] = {0.0f, 0.44f, 0.88f, 1.0f};
    c[ImGuiCol_Header] = kCard; c[ImGuiCol_HeaderHovered] = kInput; c[ImGuiCol_HeaderActive] = kInput;
    c[ImGuiCol_Text] = kText; c[ImGuiCol_TextDisabled] = kMuted; c[ImGuiCol_Separator] = kBorder;

    ImGui_ImplWin32_Init(static_cast<HWND>(hwnd_));
    ImGui_ImplDX11_Init(static_cast<ID3D11Device*>(device_), static_cast<ID3D11DeviceContext*>(ctx_));
    TrayIcon(true); init_ = true; return true;
}

void AppUI::Shutdown() {
    if (!init_) return;
    TrayIcon(false); ImGui_ImplDX11_Shutdown(); ImGui_ImplWin32_Shutdown(); ImGui::DestroyContext(); CleanupD3D();
    if (hwnd_) { ::DestroyWindow(static_cast<HWND>(hwnd_)); ::UnregisterClassW(L"SilenceArcUI", GetModuleHandleW(nullptr)); hwnd_ = nullptr; }
    init_ = false;
}

bool AppUI::ShouldClose() const {
    MSG msg;
    while (::PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        ::TranslateMessage(&msg); ::DispatchMessageW(&msg);
        if (msg.message == WM_QUIT) return true;
    }
    return false;
}

void AppUI::BeginFrame() { if (init_) { ImGui_ImplDX11_NewFrame(); ImGui_ImplWin32_NewFrame(); ImGui::NewFrame(); } }

void AppUI::Render() {
    if (!init_) return;
    auto* f_title = static_cast<ImFont*>(font_title_);
    auto* f_sub   = static_cast<ImFont*>(font_sub_);
    smooth_level_ += (state_.output_level - smooth_level_) * 0.30f;

    RECT rc{}; ::GetClientRect(static_cast<HWND>(hwnd_), &rc);
    ImGui::SetNextWindowPos({0, 0}); ImGui::SetNextWindowSize({static_cast<float>(rc.right), static_cast<float>(rc.bottom)});
    ImGui::Begin("SilenceArc", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove);

    // Header
    if (f_title) ImGui::PushFont(f_title);
    ImGui::TextColored(kText, "SilenceArc");
    if (f_title) ImGui::PopFont();
    const char* badge = state_.backend_label.find("Arc") != std::string::npos ? "Intel Arc" : "Modo Padrão";
    float bw = ImGui::CalcTextSize(badge).x + 28.0f;
    ImGui::SameLine(ImGui::GetWindowWidth() - bw - 20.0f);
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 4.0f);
    DrawStatusDot(kGreen); ImGui::SameLine(0, 4); ImGui::TextColored(kMuted, "%s", badge);
    if (f_sub) ImGui::PushFont(f_sub);
    ImGui::TextColored(kMuted, "Voz limpa em tempo real");
    if (f_sub) ImGui::PopFont();
    ImGui::Dummy({0, 6});

    // Virtual mic card
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {14, 12});
    ImGui::BeginChild("vmic", {0, state_.virtual_mic.sink_idx >= 0 ? 64.0f : 86.0f}, true, ImGuiWindowFlags_NoScrollbar);
    if (state_.virtual_mic.sink_idx >= 0) {
        DrawStatusDot(kGreen); ImGui::SameLine(0, 4); ImGui::TextColored(kText, "Microfone virtual pronto");
        ImGui::SameLine(ImGui::GetContentRegionAvail().x + ImGui::GetCursorPosX() - 62.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, kInput);
        if (ImGui::SmallButton("Copiar")) ImGui::SetClipboardText(state_.virtual_mic.mic_pair_name.c_str());
        ImGui::PopStyleColor();
        if (f_sub) ImGui::PushFont(f_sub);
        ImGui::TextColored(kMuted, "Escolha \"CABLE Output\" no Discord, OBS ou Meet");
        if (f_sub) ImGui::PopFont();
    } else {
        DrawStatusDot(kAmber); ImGui::SameLine(0, 4); ImGui::TextColored(kText, "Microfone virtual não instalado");
        if (ImGui::Button("Instalar em 1 clique", {188, 30})) state_.request_install_vmic = true;
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button, kInput);
        if (ImGui::Button("Atualizar", {96, 30})) state_.request_refresh_devices = true;
        ImGui::PopStyleColor();
    }
    ImGui::EndChild();
    ImGui::Dummy({0, 4});

    // Main microphone card
    ImGui::BeginChild("mic_card", {0, state_.monitor_self_enabled ? 416.0f : 362.0f}, true, ImGuiWindowFlags_NoScrollbar);
    float cw = ImGui::GetContentRegionAvail().x;
    ImGui::TextColored(kText, "Seu microfone");
    ImGui::SameLine(ImGui::GetCursorPosX() + cw - 42.0f);
    ToggleSwitch("##master", &state_.noise_suppression_enabled);
    ComboDev("##mic_in", state_.selected_input, state_.input_devices);
    ImGui::Dummy({0, 2});

    // Segmented presets
    int active_p = (state_.suppression_limit_db <= 28.0f) ? 0 : (state_.suppression_limit_db >= 65.0f ? 2 : 1);
    const char* pnames[3] = {"Suave", "Equilibrado", "Forte"};
    float pw = (ImGui::GetContentRegionAvail().x - 16.0f) / 3.0f;
    for (int i = 0; i < 3; ++i) {
        if (i > 0) ImGui::SameLine(0, 8);
        ImGui::PushStyleColor(ImGuiCol_Button, active_p == i ? kAccent : kInput);
        if (ImGui::Button(pnames[i], {pw, 30})) {
            if (i == 0) { state_.suppression_limit_db = 20.0f; state_.pf_beta = 0.005f; state_.lsnr_gate_db = -100.0f; }
            if (i == 1) { state_.suppression_limit_db = 40.0f; state_.pf_beta = 0.015f; state_.lsnr_gate_db = -14.0f; }
            if (i == 2) { state_.suppression_limit_db = 80.0f; state_.pf_beta = 0.025f; state_.lsnr_gate_db = -13.0f; }
        }
        ImGui::PopStyleColor();
    }
    ImGui::Dummy({0, 2});

    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.0f%%", state_.suppression_limit_db);
    LabeledSlider("##lim", "Redução de ruído", buf, &state_.suppression_limit_db, 0.0f, 100.0f);
    std::snprintf(buf, sizeof(buf), "+%.0f%%", state_.input_gain_db * (200.0f / 24.0f));
    LabeledSlider("##igain", "Volume da entrada", buf, &state_.input_gain_db, 0.0f, 24.0f);
    std::snprintf(buf, sizeof(buf), "+%.0f%%", state_.output_boost_db * (200.0f / 24.0f));
    LabeledSlider("##oboost", "Amplificador de voz", buf, &state_.output_boost_db, 0.0f, 24.0f);

    ImGui::Dummy({0, 2});
    if (f_sub) ImGui::PushFont(f_sub);
    ImGui::TextColored(kMuted, "Sua voz agora");
    if (f_sub) ImGui::PopFont();
    VoiceMeter(smooth_level_);
    ImGui::Dummy({0, 2});
    ImGui::Separator();
    ImGui::Dummy({0, 2});

    ToggleRow("##pro", "Limpeza avançada de voz", "Corta chiado, ventilador e pausas", &state_.pro_quality_enabled, f_sub);
    ToggleRow("##mon", "Ouvir minha voz (teste)", nullptr, &state_.monitor_self_enabled, f_sub);
    if (state_.monitor_self_enabled) {
        if (f_sub) ImGui::PushFont(f_sub);
        ImGui::TextColored(kMuted, "Fone para ouvir:");
        if (f_sub) ImGui::PopFont();
        ComboDev("##mon_out", state_.selected_monitor, state_.output_devices);
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();

    ImGui::Dummy({0, 2});
    if (ImGui::CollapsingHeader("Mais opções")) {
        ImGui::Dummy({0, 2});
        ToggleRow("##spk_en", "Limpar som de quem fala na call", nullptr, &state_.speaker_denoise_enabled, f_sub);
        if (state_.speaker_denoise_enabled) {
            ComboDev("##spk_in", state_.selected_spk_in, state_.input_devices);
            ComboDev("##spk_out", state_.selected_spk_out, state_.output_devices);
            std::snprintf(buf, sizeof(buf), "%.0f%%", state_.speaker_limit_db);
            LabeledSlider("##spk_lim", "Redução de ruído da call", buf, &state_.speaker_limit_db, 0.0f, 100.0f);
        }
        if (f_sub) ImGui::PushFont(f_sub);
        ImGui::TextColored(kMuted, "Saída do microfone");
        if (f_sub) ImGui::PopFont();
        ComboDev("##out_man", state_.selected_output, state_.output_devices);
        ToggleRow("##min_tray", "Iniciar minimizado na bandeja", nullptr, &state_.start_minimized, f_sub);
        std::snprintf(buf, sizeof(buf), "%.0f%%", state_.transparency * 100.0f);
        LabeledSlider("##alpha", "Transparência da janela", buf, &state_.transparency, 0.35f, 1.0f);
        SetTransparency(state_.transparency);
    }
    ImGui::End();
}

void AppUI::EndFrame() {
    if (!init_) return;
    ImGui::Render();
    const float a = state_.transparency, clr[4] = {kBg.x * a, kBg.y * a, kBg.z * a, a};
    auto* rtv = static_cast<ID3D11RenderTargetView*>(rtv_); auto* c = static_cast<ID3D11DeviceContext*>(ctx_);
    c->OMSetRenderTargets(1, &rtv, nullptr); c->ClearRenderTargetView(rtv, clr);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData()); static_cast<IDXGISwapChain*>(swap_)->Present(1, 0);
}

void AppUI::ShowWindow(bool show) {
    if (!hwnd_) return;
    ::ShowWindow(static_cast<HWND>(hwnd_), show ? SW_RESTORE : SW_HIDE);
    if (show) ::SetForegroundWindow(static_cast<HWND>(hwnd_));
}

void AppUI::UpdateSignalLevels(float in_rms, float out_rms, float reduction_db) {
    state_.input_level = std::clamp(in_rms * 3.0f, 0.0f, 1.0f);
    state_.output_level = std::clamp(out_rms * 3.0f, 0.0f, 1.0f);
    state_.db_reduction = std::max(0.0f, reduction_db);
}

void AppUI::SetTransparency(float alpha) {
    state_.transparency = alpha; if (!hwnd_) return;
    auto h = static_cast<HWND>(hwnd_); LONG ex = ::GetWindowLongW(h, GWL_EXSTYLE);
    ::SetWindowLongW(h, GWL_EXSTYLE, alpha < 1.0f ? (ex | WS_EX_LAYERED) : (ex & ~WS_EX_LAYERED));
    if (alpha < 1.0f) ::SetLayeredWindowAttributes(h, 0, static_cast<BYTE>(255 * alpha), LWA_ALPHA);
}

void AppUI::TrayIcon(bool add) {
    NOTIFYICONDATAW nid{}; nid.cbSize = sizeof(nid); nid.hWnd = static_cast<HWND>(hwnd_); nid.uID = 1001;
    nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP; nid.uCallbackMessage = WM_TRAYICON;
    nid.hIcon = LoadIconW(nullptr, IDI_APPLICATION); wcscpy_s(nid.szTip, L"SilenceArc");
    Shell_NotifyIconW(add ? NIM_ADD : NIM_DELETE, &nid);
}

bool AppUI::CreateD3D() {
    DXGI_SWAP_CHAIN_DESC sd{}; sd.BufferCount = 2; sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; sd.OutputWindow = static_cast<HWND>(hwnd_);
    sd.SampleDesc.Count = 1; sd.Windowed = TRUE; sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
    const D3D_FEATURE_LEVEL lvls[2] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0}; D3D_FEATURE_LEVEL out_l;
    IDXGISwapChain* sw = nullptr; ID3D11Device* dv = nullptr; ID3D11DeviceContext* cx = nullptr;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, lvls, 2, D3D11_SDK_VERSION, &sd, &sw, &dv, &out_l, &cx);
    if (hr != S_OK) hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, lvls, 2, D3D11_SDK_VERSION, &sd, &sw, &dv, &out_l, &cx);
    if (hr != S_OK) return false;
    ID3D11Texture2D* bb = nullptr; sw->GetBuffer(0, IID_PPV_ARGS(&bb));
    ID3D11RenderTargetView* rtv = nullptr; dv->CreateRenderTargetView(bb, nullptr, &rtv); bb->Release();
    swap_ = sw; device_ = dv; ctx_ = cx; rtv_ = rtv; return true;
}

void AppUI::CleanupD3D() {
    if (rtv_) { static_cast<ID3D11RenderTargetView*>(rtv_)->Release(); rtv_ = nullptr; }
    if (swap_) { static_cast<IDXGISwapChain*>(swap_)->Release(); swap_ = nullptr; }
    if (ctx_) { static_cast<ID3D11DeviceContext*>(ctx_)->Release(); ctx_ = nullptr; }
    if (device_) { static_cast<ID3D11Device*>(device_)->Release(); device_ = nullptr; }
}
} // namespace silence_arc::infra
