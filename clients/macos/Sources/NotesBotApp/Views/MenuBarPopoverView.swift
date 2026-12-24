import AppKit
import SwiftUI

struct MenuBarPopoverView: View {
    @Environment(AppState.self) private var appState
    let onOpenMain: () -> Void
    let onQuit: () -> Void

    @State private var quickInput = ""
    @State private var lastReply: AgentResponse?
    @State private var lastReplyAt: Date?
    @FocusState private var isInputFocused: Bool

    private let replyTTLSeconds: TimeInterval = 60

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

            // Clean human-readable reply summary with compact mini cards
            if let reply = lastReply {
                TrayReplySummary(
                    reply: reply,
                    onOpenMain: onOpenMain,
                    onDismiss: {
                        lastReply = nil
                        lastReplyAt = nil
                    }
                )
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
            } else if appState.pendingPrompts.count <= 2 {
                VStack(spacing: 10) {
                    ForEach(appState.pendingPrompts) { prompt in
                        TrayPromptRow(prompt: prompt)
                    }
                }
                .fixedSize(horizontal: false, vertical: true)
            } else {
                ScrollView {
                    VStack(spacing: 10) {
                        ForEach(appState.pendingPrompts.prefix(6)) { prompt in
                            TrayPromptRow(prompt: prompt)
                        }
                    }
                    .padding(.vertical, 1)
                }
                .frame(height: 280)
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
            if let at = lastReplyAt, Date().timeIntervalSince(at) > replyTTLSeconds {
                lastReply = nil
                lastReplyAt = nil
            }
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
            lastReplyAt = lastReply == nil ? nil : Date()
        }
    }
}

private struct TrayReplySummary: View {
    let reply: AgentResponse
    let onOpenMain: () -> Void
    let onDismiss: () -> Void

    private var cleanStatus: String {
        let raw = reply.response.trimmingCharacters(in: .whitespacesAndNewlines)
        if raw.hasPrefix("{") || raw.contains("\"prompt\"") || raw.contains("\"output\"") {
            return reply.output.isEmpty ? "Done." : ""
        }
        return raw
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                if !cleanStatus.isEmpty {
                    Text(cleanStatus)
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }
                Spacer(minLength: 4)
                Button(action: onDismiss) {
                    Image(systemName: "xmark")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
                .help("Dismiss reply")
            }
            if !reply.output.isEmpty {
                ScrollView {
                    VStack(spacing: 6) {
                        ForEach(reply.output.prefix(3)) { item in
                            TrayMiniCard(item: item, onOpenMain: onOpenMain)
                        }
                    }
                }
                .frame(maxHeight: reply.output.count > 1 ? 210 : .infinity)
                .fixedSize(horizontal: false, vertical: reply.output.count == 1)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

private struct TrayMiniCard: View {
    @Environment(AppState.self) private var appState
    let item: OutputItem
    let onOpenMain: () -> Void
    @State private var editingItem: EditableItem?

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

    private var isCodeLike: Bool {
        item.kind == "page_card" || item.kind == "command_snippet"
    }

    private var liveEditable: EditableItem? {
        guard let ptr = item.pointer else { return nil }
        switch item.kind {
        case "page_card":
            return appState.livePage(for: ptr).map(EditableItem.page)
        case "event_card":
            return appState.liveEvent(for: ptr).map(EditableItem.event)
        case "todo_card":
            return appState.liveTodo(for: ptr).map(EditableItem.todo)
        case "reminder_card":
            return appState.liveReminder(for: ptr).map(EditableItem.reminder)
        default:
            return nil
        }
    }

    private var displayPointer: String? {
        switch liveEditable {
        case .page(let p): return p.pointer
        case .event(let e): return e.pointer
        case .todo(let t): return t.pointer
        case .reminder(let r): return r.pointer
        case nil: return item.pointer
        }
    }

    private var displayTitle: String {
        switch liveEditable {
        case .page(let p): return p.title
        case .event(let e): return e.title
        case .todo(let t): return t.title
        case .reminder(let r): return r.message
        case nil: return item.title
        }
    }

    private var displayBody: String {
        switch liveEditable {
        case .page(let p): return p.body
        case .event(let e): return e.description
        case .todo(let t): return t.notes
        case .reminder(let r): return r.triggerAt
        case nil: return item.body
        }
    }

    private var subtitleText: String? {
        if item.kind == "reminder_card" {
            let raw: String
            if case .reminder(let r) = liveEditable {
                raw = r.triggerAt
            } else {
                raw = item.meta["trigger_at"]?.stringValue ?? item.body
            }
            return DateFormatters.formatDisplayWithRelative(raw)
        }
        if item.kind == "event_card" {
            if case .event(let e) = liveEditable {
                return DateFormatters.formatEventRange(startRaw: e.startAt, endRaw: e.endAt)
            }
            if let start = item.meta["start_at"]?.stringValue {
                return DateFormatters.formatEventRange(
                    startRaw: start,
                    endRaw: item.meta["end_at"]?.stringValue
                )
            }
        }
        if item.kind == "todo_card" {
            if case .todo(let t) = liveEditable {
                return t.dueAt.map { "Due \(DateFormatters.formatDisplayWithRelative($0))" }
            }
            if let due = item.meta["due_at"]?.stringValue {
                return "Due \(DateFormatters.formatDisplayWithRelative(due))"
            }
        }
        return nil
    }

    private var nonActiveStatusBadge: (text: String, color: Color)? {
        if item.kind == "reminder_card" {
            let status: String?
            if case .reminder(let r) = liveEditable {
                status = r.status
            } else {
                status = item.meta["status"]?.stringValue
            }
            switch status {
            case "triggered": return ("Triggered", .orange)
            case "completed": return ("Completed", .green)
            case "dismissed": return ("Dismissed", .gray)
            default: return nil
            }
        }
        if item.kind == "todo_card" {
            let status: String?
            if case .todo(let t) = liveEditable {
                status = t.status
            } else {
                status = item.meta["status"]?.stringValue
            }
            switch status {
            case "done": return ("Done", .green)
            case "cancelled": return ("Cancelled", .gray)
            default: return nil
            }
        }
        return nil
    }

    var body: some View {
        let (icon, color) = iconAndColor
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(color)
                Text(displayTitle)
                    .font(.callout.weight(.semibold))
                    .lineLimit(1)
                if let badge = nonActiveStatusBadge {
                    Text(badge.text)
                        .font(.caption2.bold())
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(badge.color.opacity(0.18))
                        .foregroundStyle(badge.color)
                        .clipShape(Capsule())
                }
                Spacer(minLength: 4)
                if item.meta["already_existed"]?.boolValue == true {
                    Text("Existing")
                        .font(.caption2)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.secondary.opacity(0.15))
                        .clipShape(Capsule())
                }
                if let editable = liveEditable {
                    Button {
                        editingItem = editable
                    } label: {
                        Image(systemName: "pencil")
                            .font(.caption)
                    }
                    .buttonStyle(.borderless)
                    .help("Edit")
                }
                if isCodeLike && !displayBody.isEmpty {
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(displayBody, forType: .string)
                        appState.statusBanner = "Copied."
                    } label: {
                        Image(systemName: "doc.on.doc")
                            .font(.caption)
                    }
                    .buttonStyle(.borderless)
                    .help("Copy content")
                }
            }

            if let subtitle = subtitleText {
                Label(subtitle, systemImage: "clock")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            if item.kind == "calculation_result" && !displayBody.isEmpty {
                Text(displayBody)
                    .font(.headline)
                    .textSelection(.enabled)
            } else if isCodeLike && !displayBody.isEmpty {
                Text(displayBody)
                    .font(.caption.monospaced())
                    .textSelection(.enabled)
                    .lineLimit(2)
                    .padding(6)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color(nsColor: .textBackgroundColor))
                    .clipShape(RoundedRectangle(cornerRadius: 5))
            } else if item.kind != "reminder_card" && !displayBody.isEmpty {
                Text(displayBody)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            if let ptr = displayPointer {
                Button {
                    appState.jump(toPointer: ptr)
                    onOpenMain()
                } label: {
                    Text(ptr)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary.opacity(0.85))
                        .lineLimit(1)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(color.opacity(0.28), lineWidth: 1)
        )
        .sheet(item: $editingItem) { target in
            EditableItemSheet(item: target)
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
                .fixedSize(horizontal: false, vertical: true)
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
