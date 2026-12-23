import AppKit
import SwiftUI

struct CommandView: View {
    @Environment(AppState.self) private var appState
    @State private var inputText = ""
    @FocusState private var isComposerFocused: Bool

    private let exampleCommands = [
        "Remember in work: ffmpeg command to embed cover art",
        "Search my ffmpeg note",
        "6 * 7"
    ]

    var body: some View {
        VStack(spacing: 0) {
            // Header
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Command")
                        .font(.title2.bold())
                    Text("Short structured turns — results render as pointer cards below.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Clear context") {
                    Task { await appState.resetConversationContext() }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(appState.commandHistory.isEmpty && appState.activePromptFromTurn == nil)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)

            Divider()

            // Main area: properly centered empty state vs scrollable history
            if appState.commandHistory.isEmpty {
                VStack(spacing: 16) {
                    Image(systemName: "terminal")
                        .font(.system(size: 38, weight: .light))
                        .foregroundStyle(.secondary)

                    Text("Ready")
                        .font(.title3.weight(.semibold))

                    Text("Ask to save, search, schedule, or calculate.")
                        .font(.callout)
                        .foregroundStyle(.secondary)

                    VStack(spacing: 8) {
                        ForEach(exampleCommands, id: \.self) { example in
                            Button {
                                inputText = example
                                isComposerFocused = true
                            } label: {
                                Text(example)
                                    .font(.callout)
                                    .foregroundStyle(.primary.opacity(0.85))
                                    .padding(.horizontal, 14)
                                    .padding(.vertical, 7)
                                    .background(Color.secondary.opacity(0.1))
                                    .clipShape(Capsule())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.top, 4)
                }
                .padding(32)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 16) {
                        ForEach(appState.commandHistory) { entry in
                            TurnResultCard(entry: entry)
                        }
                    }
                    .padding(20)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }

            Divider()

            // Comfortable multiline command composer
            HStack(alignment: .bottom, spacing: 12) {
                ZStack(alignment: .topLeading) {
                    if inputText.isEmpty {
                        Text("Ask or command notes-bot…")
                            .font(.body)
                            .foregroundStyle(.secondary.opacity(0.7))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 2)
                            .allowsHitTesting(false)
                    }
                    TextField("", text: $inputText, axis: .vertical)
                        .font(.body)
                        .textFieldStyle(.plain)
                        .lineLimit(2...5)
                        .focused($isComposerFocused)
                        .onSubmit { submit() }
                        .disabled(appState.isBusy)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 12)
                .frame(minHeight: 54, alignment: .topLeading)
                .background(Color(nsColor: .textBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 12))
                .overlay(
                    RoundedRectangle(cornerRadius: 12)
                        .stroke(
                            isComposerFocused ? Color.accentColor.opacity(0.8) : Color.secondary.opacity(0.28),
                            lineWidth: isComposerFocused ? 1.5 : 1
                        )
                )

                VStack(spacing: 4) {
                    if appState.isBusy {
                        ProgressView()
                            .controlSize(.small)
                            .frame(width: 76, height: 38)
                    } else {
                        Button {
                            submit()
                        } label: {
                            Text("Send")
                                .font(.callout.weight(.semibold))
                                .frame(width: 76, height: 34)
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        .keyboardShortcut(.return, modifiers: .command)
                    }
                    Text("⌘↩ send")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 14)
            .background(.bar)
        }
        .onAppear { isComposerFocused = true }
    }

    private func submit() {
        let msg = inputText
        guard !msg.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !appState.isBusy else {
            return
        }
        inputText = ""
        Task { await appState.submitCommand(msg) }
    }
}

private struct TurnResultCard: View {
    @Environment(AppState.self) private var appState
    let entry: TurnHistoryEntry

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(entry.userMessage)
                    .font(.callout.weight(.medium))
                Spacer()
                Text(entry.timestamp, style: .time)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            if !entry.response.response.isEmpty {
                Text(entry.response.response)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Color.secondary.opacity(0.12))
                    .clipShape(Capsule())
            }

            if let prompt = entry.response.prompt {
                InlineAgentPromptView(prompt: prompt)
            }

            if !entry.response.output.isEmpty {
                ForEach(entry.response.output) { item in
                    OutputItemCard(item: item)
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.05))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}

private struct InlineAgentPromptView: View {
    @Environment(AppState.self) private var appState
    let prompt: AgentPrompt

    var body: some View {
        let isStillOpen = prompt.persistedPromptId.map { pid in
            appState.pendingPrompts.contains(where: { $0.id == pid })
        } ?? true

        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: prompt.kind == "confirm_action" ? "questionmark.circle.fill" : "sparkles")
                    .foregroundStyle(.orange)
                Text(prompt.message)
                    .font(.callout)
            }
            if isStillOpen {
                HStack(spacing: 8) {
                    ForEach(prompt.options) { opt in
                        Button(opt.label) {
                            if let pid = prompt.persistedPromptId {
                                Task {
                                    await appState.respondToPrompt(promptId: pid, optionId: opt.id)
                                }
                            } else {
                                Task { await appState.submitCommand(opt.label) }
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(opt.id == "confirm_delete" ? .red : (opt.id == "cancel" ? .gray : .accentColor))
                        .controlSize(.small)
                    }
                }
            } else {
                Text("Resolved.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.orange.opacity(0.1))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }
}

private struct OutputItemCard: View {
    @Environment(AppState.self) private var appState
    let item: OutputItem

    private var iconAndColor: (String, Color) {
        switch item.kind {
        case "page_card": return ("doc.text", .blue)
        case "book_card": return ("book.closed", .indigo)
        case "event_card": return ("calendar", .teal)
        case "todo_card": return ("checkmark.square", .green)
        case "reminder_card": return ("bell", .orange)
        case "calculation_result": return ("function", .purple)
        case "command_snippet": return ("chevron.left.forwardslash.chevron.right", .mint)
        default: return ("square.grid.2x2", .secondary)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: iconAndColor.0)
                    .foregroundStyle(iconAndColor.1)
                Text(item.title)
                    .font(.headline)
                Spacer()
                if item.meta["already_existed"]?.boolValue == true {
                    Text("Existing")
                        .font(.caption2)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.secondary.opacity(0.15))
                        .clipShape(Capsule())
                }
                if !item.body.isEmpty {
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(item.body, forType: .string)
                        appState.statusBanner = "Copied."
                    } label: {
                        Image(systemName: "doc.on.doc")
                    }
                    .buttonStyle(.borderless)
                    .help("Copy content")
                }
            }

            if let ptr = item.pointer {
                Button {
                    appState.jump(toPointer: ptr)
                } label: {
                    Text(ptr)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            }

            if !item.body.isEmpty {
                Text(item.body)
                    .font(item.kind == "calculation_result" ? .title3.monospaced() : .body.monospaced())
                    .textSelection(.enabled)
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.background)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
            }
        }
        .padding(12)
        .background(.background.opacity(0.8))
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(iconAndColor.1.opacity(0.25), lineWidth: 1)
        )
    }
}
