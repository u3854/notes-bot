import AppKit
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    weak var appState: AppState?
    weak var mainWindow: NSWindow?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showMainWindow()
        return true
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        // Hide to menu bar tray AND remove Dock icon while keeping core + reminders alive.
        sender.orderOut(nil)
        NSApp.setActivationPolicy(.accessory)
        return false
    }

    func applicationWillTerminate(_ notification: Notification) {
        appState?.shutdown()
    }

    func showMainWindow() {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        if let win = mainWindow ?? NSApp.windows.first(where: { $0.canBecomeMain }) {
            win.makeKeyAndOrderFront(nil)
        }
    }
}

private struct WindowCloseInterceptor: NSViewRepresentable {
    let delegate: AppDelegate

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        DispatchQueue.main.async {
            if let window = view.window {
                delegate.mainWindow = window
                window.delegate = delegate
            }
        }
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        DispatchQueue.main.async {
            if let window = nsView.window, window.delegate !== delegate {
                delegate.mainWindow = window
                window.delegate = delegate
            }
        }
    }
}

@main
struct NotesBotApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var appState = AppState()

    var body: some Scene {
        WindowGroup("Notes Bot") {
            RootView()
                .environment(appState)
                .background(WindowCloseInterceptor(delegate: appDelegate))
                .frame(minWidth: 920, minHeight: 620)
                .onAppear {
                    appDelegate.appState = appState
                    appState.start()
                }
        }
        .defaultSize(width: 1120, height: 740)

        MenuBarExtra {
            MenuBarPopoverView(
                onOpenMain: {
                    appDelegate.showMainWindow()
                },
                onQuit: {
                    appState.shutdown()
                    NSApp.terminate(nil)
                }
            )
            .environment(appState)
        } label: {
            if appState.pendingPrompts.isEmpty {
                Image(systemName: "note.text")
            } else {
                HStack(spacing: 3) {
                    Image(systemName: "bell.badge.fill")
                        .symbolRenderingMode(.palette)
                        .foregroundStyle(.orange, .primary)
                    Text("\(appState.pendingPrompts.count)")
                        .font(.caption.bold())
                }
            }
        }
        .menuBarExtraStyle(.window)
    }
}

struct RootView: View {
    @Environment(AppState.self) private var appState

    var body: some View {
        @Bindable var state = appState

        NavigationSplitView {
            List(NavSection.allCases, selection: $state.selectedSection) { section in
                HStack {
                    Label(section.rawValue, systemImage: section.symbol)
                    Spacer()
                    if section == .reminders && !appState.pendingPrompts.isEmpty {
                        Text("\(appState.pendingPrompts.count)")
                            .font(.caption2.bold())
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.orange.opacity(0.25))
                            .foregroundStyle(.orange)
                            .clipShape(Capsule())
                    }
                }
                .tag(section)
            }
            .navigationSplitViewColumnWidth(min: 170, ideal: 190, max: 230)
            .safeAreaInset(edge: .bottom) {
                ConnectionFooter()
            }
        } detail: {
            VStack(spacing: 0) {
                if !appState.pendingPrompts.isEmpty {
                    PromptsBanner()
                    Divider()
                }
                if let err = appState.errorMessage {
                    HStack(spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(.red)
                        Text(err)
                            .font(.callout)
                            .lineLimit(2)
                        Spacer()
                        Button("Retry") { appState.reconnect() }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        Button("Dismiss") { appState.errorMessage = nil }
                            .buttonStyle(.borderless)
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(Color.red.opacity(0.1))
                    Divider()
                } else if let status = appState.statusBanner {
                    HStack(spacing: 8) {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                        Text(status)
                            .font(.callout)
                        Spacer()
                        Button("Dismiss") { appState.statusBanner = nil }
                            .buttonStyle(.borderless)
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6)
                    .background(Color.green.opacity(0.08))
                    Divider()
                }

                Group {
                    switch appState.selectedSection {
                    case .command:
                        CommandView()
                    case .library:
                        LibraryView()
                    case .calendar:
                        CalendarView()
                    case .todos:
                        TodosView()
                    case .reminders:
                        RemindersView()
                    case .settings:
                        SettingsView()
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button {
                    Task { await appState.refreshAll() }
                } label: {
                    Label("Refresh", systemImage: "arrow.clockwise")
                }
            }
        }
    }
}

private struct ConnectionFooter: View {
    @Environment(AppState.self) private var appState

    var body: some View {
        HStack(spacing: 10) {
            if appState.isStartingCore {
                ProgressView()
                    .controlSize(.mini)
                Text("Starting…")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                StatusDotLabel(
                    label: "Core",
                    color: appState.isConnected ? .green : .red
                )
                StatusDotLabel(
                    label: "LLM",
                    color: appState.llmReachable == true
                        ? .green
                        : (appState.llmReachable == false ? .red : .gray)
                )
            }
            Spacer()
            Button {
                appState.reconnect()
            } label: {
                Image(systemName: "bolt.horizontal")
            }
            .buttonStyle(.borderless)
            .help("Reconnect / restart notes-core")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(.bar)
    }
}
