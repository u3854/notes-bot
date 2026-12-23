import SwiftUI

struct MenuBarPopoverView: View {
    @Environment(AppState.self) private var appState
    let onOpenMain: () -> Void
    let onQuit: () -> Void

    @State private var quickInput = ""
    @State private var lastReply: AgentResponse?
    @FocusState private var isInputFocused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            // Compact status bar: Core + LLM (llama-server) indicators
            HStack(spacing: 12) {
                StatusDotLabel(
                    label: appState.isStartingCore ? "Core…" : "Core",
                    color: appState.isStartingCore ? .orange : (appState.isConnected ? .green : .red)
                )
                StatusDotLabel(
                    label: "LLM",
                    color: appState.llmReachable == true ? .green : (appState.llmReachable == false ? .red : .gray)
                )
                Spacer()
                Button {
                    Task {
                        await appState.refreshHealthOnly()
                        await appState.refreshDataOnly()
                    }
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.caption)
                }
                .buttonStyle(.borderless)
                .help("Refresh status & alerts")
            }

            Divider()

            // Minimal quick input
            HStack(spacing: 6) {
                TextField("Quick command or note…", text: $quickInput)
                    .textFieldStyle(.roundedBorder)
                    .focused($isInputFocused)
                    .onSubmit { sendQuickCommand() }
                    .disabled(appState.isBusy || !appState.isConnected)

                if appState.isBusy {
                    ProgressView()
                        .controlSize(.small)
                        .frame(width: 24, height: 24)
                } else {
                    Button {
                        sendQuickCommand()
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.title3)
                    }
                    .buttonStyle(.borderless)
                    .disabled(
                        quickInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        || !appState.isConnected
                    )
                }
            }

            if let reply = lastReply {
                VStack(alignment: .leading, spacing: 4) {
                    if !reply.response.isEmpty {
                        Text(reply.response)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                    }
                    ForEach(reply.output.prefix(2)) { item in
                        HStack(spacing: 6) {
                            Text(item.title)
                                .font(.caption)
                                .lineLimit(1)
                            Spacer()
                            if let ptr = item.pointer {
                                Text(ptr)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                        }
                    }
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.secondary.opacity(0.08))
                .clipShape(RoundedRectangle(cornerRadius: 8))
            }

            Divider()

            // Minimal Notifications / Reminders section
            HStack {
                Text("Alerts & Reminders")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if !appState.pendingPrompts.isEmpty {
                    Text("\(appState.pendingPrompts.count)")
                        .font(.caption2.bold())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1)
                        .background(Color.orange.opacity(0.2))
                        .foregroundStyle(.orange)
                        .clipShape(Capsule())
                }
            }

            if appState.pendingPrompts.isEmpty {
                Text("No pending reminders or confirmations.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 4)
            } else {
                ScrollView {
                    VStack(spacing: 8) {
                        ForEach(appState.pendingPrompts.prefix(5)) { prompt in
                            TrayPromptRow(prompt: prompt)
                        }
                    }
                }
                .frame(maxHeight: 200)
            }

            Divider()

            // Footer actions
            HStack {
                Button("Open Notes Bot") {
                    onOpenMain()
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)

                Spacer()

                Button("Quit") {
                    onQuit()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .keyboardShortcut("q")
            }
        }
        .padding(12)
        .frame(width: 316)
        .onAppear {
            isInputFocused = true
            Task { await appState.refreshHealthOnly() }
        }
    }

    private func sendQuickCommand() {
        let msg = quickInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !msg.isEmpty, !appState.isBusy else { return }
        quickInput = ""
        Task {
            await appState.submitCommand(msg)
            lastReply = appState.commandHistory.first?.response
        }
    }
}

private struct TrayPromptRow: View {
    @Environment(AppState.self) private var appState
    let prompt: PendingPromptRecord

    private var accent: Color {
        switch prompt.kind {
        case "reminder_due": return .orange
        case "confirm_event_closure": return .blue
        case "confirm_action":
            return (prompt.payload["action"]?.stringValue == "delete_page") ? .red : .purple
        default: return .gray
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(prompt.message)
                .font(.caption)
                .lineLimit(2)
            HStack(spacing: 6) {
                ForEach(prompt.options) { opt in
                    if opt.id == "confirm_delete" || opt.id == "stop" {
                        Button(opt.label, role: .destructive) {
                            Task {
                                await appState.respondToPrompt(promptId: prompt.id, optionId: opt.id)
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                        .controlSize(.mini)
                    } else if opt.id == "complete" || opt.id == "update" || opt.id == "close" {
                        Button(opt.label) {
                            Task {
                                await appState.respondToPrompt(promptId: prompt.id, optionId: opt.id)
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.mini)
                    } else {
                        Button(opt.label) {
                            Task {
                                await appState.respondToPrompt(promptId: prompt.id, optionId: opt.id)
                            }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }
                }
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(accent.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(accent.opacity(0.28), lineWidth: 1)
        )
    }
}

struct StatusDotLabel: View {
    let label: String
    let color: Color

    var body: some View {
        HStack(spacing: 5) {
            Circle()
                .fill(color)
                .frame(width: 7, height: 7)
            Text(label)
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)
        }
    }
}
