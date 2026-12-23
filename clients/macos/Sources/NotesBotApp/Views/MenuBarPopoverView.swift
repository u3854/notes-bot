import SwiftUI

struct MenuBarPopoverView: View {
    @Environment(AppState.self) private var appState
    let onOpenMain: () -> Void
    let onQuit: () -> Void

    @State private var quickInput = ""
    @State private var lastReply: AgentResponse?
    @FocusState private var isInputFocused: Bool

    private var triggeredCount: Int {
        appState.pendingPrompts.count
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Header: Core + LLM status indicators + refresh
            HStack(spacing: 14) {
                StatusDotLabel(
                    label: appState.isStartingCore ? "Core…" : "Core",
                    color: appState.isStartingCore
                        ? .orange
                        : (appState.isConnected ? .green : .red)
                )
                StatusDotLabel(
                    label: "LLM",
                    color: appState.llmReachable == true
                        ? .green
                        : (appState.llmReachable == false ? .red : .gray)
                )
                Spacer()
                Button {
                    Task {
                        await appState.refreshHealthOnly()
                        await appState.refreshDataOnly()
                    }
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.callout)
                }
                .buttonStyle(.borderless)
                .help("Refresh status & alerts")
            }

            // Quick command input
            HStack(spacing: 8) {
                TextField("Quick command or reminder…", text: $quickInput)
                    .textFieldStyle(.plain)
                    .font(.body)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 9)
                    .background(Color(nsColor: .textBackgroundColor))
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10)
                            .stroke(
                                isInputFocused
                                    ? Color.accentColor.opacity(0.8)
                                    : Color.secondary.opacity(0.3),
                                lineWidth: 1.2
                            )
                    )
                    .focused($isInputFocused)
                    .onSubmit { sendQuickCommand() }
                    .disabled(appState.isBusy || !appState.isConnected)

                if appState.isBusy {
                    ProgressView()
                        .controlSize(.small)
                        .frame(width: 56, height: 34)
                } else {
                    Button("Send") {
                        sendQuickCommand()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.regular)
                    .disabled(
                        quickInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        || !appState.isConnected
                    )
                }
            }

            // Clean human-readable reply summary (never raw JSON)
            if let reply = lastReply {
                TrayReplySummary(reply: reply)
            }

            Divider()

            // Missed / Triggered Alerts & Pending Confirmations
            HStack {
                Text("Missed & Active Alerts")
                    .font(.callout.weight(.semibold))
                Spacer()
                if triggeredCount > 0 {
                    Text("\(triggeredCount)")
                        .font(.caption.bold())
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.orange.opacity(0.22))
                        .foregroundStyle(.orange)
                        .clipShape(Capsule())
                }
            }

            if appState.pendingPrompts.isEmpty {
                HStack(spacing: 8) {
                    Image(systemName: "bell.slash")
                        .foregroundStyle(.secondary)
                    Text("No missed reminders or alerts.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 6)
            } else {
                ScrollView {
                    VStack(spacing: 10) {
                        ForEach(appState.pendingPrompts.prefix(6)) { prompt in
                            TrayPromptRow(prompt: prompt)
                        }
                    }
                }
                .frame(maxHeight: 240)
            }

            Divider()

            // Footer with comfortable full-size buttons
            HStack(spacing: 10) {
                Button("Open Notes Bot") {
                    onOpenMain()
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)

                Spacer()

                Button("Quit") {
                    onQuit()
                }
                .buttonStyle(.bordered)
                .controlSize(.regular)
                .keyboardShortcut("q")
            }
        }
        .padding(16)
        .frame(width: 364)
        .onAppear {
            isInputFocused = true
            Task {
                await appState.refreshHealthOnly()
                await appState.refreshDataOnly()
            }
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

private struct TrayReplySummary: View {
    let reply: AgentResponse

    private var cleanStatus: String {
        let raw = reply.response.trimmingCharacters(in: .whitespacesAndNewlines)
        if raw.hasPrefix("{") || raw.contains("\"prompt\"") || raw.contains("\"output\"") {
            return reply.output.isEmpty ? "Done." : "Done"
        }
        return raw
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if !cleanStatus.isEmpty {
                Text(cleanStatus)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            ForEach(reply.output.prefix(2)) { item in
                HStack(spacing: 8) {
                    Text(item.title)
                        .font(.callout.weight(.medium))
                        .lineLimit(1)
                    Spacer()
                    if item.kind == "reminder_card" {
                        Text(DateFormatters.formatDisplay(item.meta["trigger_at"]?.stringValue ?? item.body))
                            .font(.caption)
                            .foregroundStyle(.orange)
                    } else if item.kind == "event_card",
                              let start = item.meta["start_at"]?.stringValue {
                        Text(
                            DateFormatters.formatEventRange(
                                startRaw: start,
                                endRaw: item.meta["end_at"]?.stringValue
                            )
                        )
                            .font(.caption)
                            .foregroundStyle(.teal)
                            .multilineTextAlignment(.trailing)
                    } else if item.kind == "calculation_result" {
                        Text(item.body)
                            .font(.callout.weight(.semibold))
                    }
                }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.09))
        .clipShape(RoundedRectangle(cornerRadius: 10))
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

    private var scheduledTimeText: String? {
        if let raw = prompt.payload["scheduled_for"]?.stringValue
            ?? prompt.payload["scheduled_start"]?.stringValue {
            return DateFormatters.formatDisplayWithRelative(raw)
        }
        return nil
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(prompt.message)
                .font(.callout.weight(.medium))
                .lineLimit(3)

            if let when = scheduledTimeText {
                Label(when, systemImage: "clock")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 8) {
                ForEach(prompt.options) { opt in
                    if opt.id == "confirm_delete" || opt.id == "stop" {
                        Button(opt.label, role: .destructive) {
                            Task {
                                await appState.respondToPrompt(promptId: prompt.id, optionId: opt.id)
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                        .controlSize(.regular)
                    } else if opt.id == "complete" || opt.id == "update" || opt.id == "close" {
                        Button(opt.label) {
                            Task {
                                await appState.respondToPrompt(promptId: prompt.id, optionId: opt.id)
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.regular)
                    } else {
                        Button(opt.label) {
                            Task {
                                await appState.respondToPrompt(promptId: prompt.id, optionId: opt.id)
                            }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.regular)
                    }
                }
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(accent.opacity(0.09))
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(accent.opacity(0.3), lineWidth: 1)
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
                .frame(width: 8, height: 8)
            Text(label)
                .font(.callout.weight(.medium))
                .foregroundStyle(.secondary)
        }
    }
}
