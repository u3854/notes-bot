import AppKit
import SwiftUI

struct CommandView: View {
    @Environment(AppState.self) private var appState
    @State private var inputText = ""
    @FocusState private var isComposerFocused: Bool

    private let exampleCommands = [
        "Remember in work: ffmpeg command to embed cover art",
        "Remind me in 10 minutes: stand up and stretch",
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
                    Text("Short structured turns — results render as clean cards below.")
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
                            isComposerFocused
                                ? Color.accentColor.opacity(0.8)
                                : Color.secondary.opacity(0.28),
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
    @State private var showTrace = false

    private var cleanStatusText: String {
        let raw = entry.response.response.trimmingCharacters(in: .whitespacesAndNewlines)
        if raw.isEmpty { return "" }
        if raw.hasPrefix("{") || raw.contains("\"prompt\"") || raw.contains("\"output\"") {
            return entry.response.output.isEmpty ? "Done." : ""
        }
        return raw
    }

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

            HStack(alignment: .firstTextBaseline, spacing: 10) {
                if !cleanStatusText.isEmpty {
                    Text(cleanStatusText)
                        .font(.body)
                        .foregroundStyle(.primary.opacity(0.92))
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Spacer(minLength: 8)

                if !entry.response.trace.isEmpty {
                    let totalIn = entry.response.trace.compactMap(\.inputTokens).reduce(0, +)
                    let totalOut = entry.response.trace.compactMap(\.outputTokens).reduce(0, +)
                    let hasTokens = entry.response.trace.contains {
                        $0.inputTokens != nil || $0.outputTokens != nil
                    }
                    let tokenSuffix = hasTokens ? " · \(totalIn + totalOut) tok" : ""
                    Button {
                        withAnimation(.easeInOut(duration: 0.15)) { showTrace.toggle() }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: showTrace ? "chevron.down" : "chevron.right")
                                .font(.caption2)
                            Text("Trace · \(entry.response.trace.count) step\(entry.response.trace.count == 1 ? "" : "s")\(tokenSuffix)")
                                .font(.caption2.weight(.medium))
                        }
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color.secondary.opacity(0.08))
                        .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }

            if showTrace && !entry.response.trace.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(entry.response.trace) { step in
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                Image(systemName: step.ok ? "checkmark.circle.fill" : "exclamationmark.circle.fill")
                                    .foregroundStyle(step.ok ? .green : .orange)
                                    .font(.caption)
                                Text(step.agentId)
                                    .font(.caption2.monospaced().weight(.semibold))
                                    .foregroundStyle(agentColor(step.agentId))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1)
                                    .background(agentColor(step.agentId).opacity(0.14))
                                    .clipShape(Capsule())
                                Text(step.tool)
                                    .font(.caption.monospaced().bold())
                                if let action = step.action {
                                    Text(action)
                                        .font(.caption2)
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 1)
                                        .background(Color.secondary.opacity(0.15))
                                        .clipShape(Capsule())
                                }
                                Spacer()
                                if step.inputTokens != nil || step.outputTokens != nil {
                                    Text("\(step.inputTokens ?? 0) in · \(step.outputTokens ?? 0) out")
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(.secondary)
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 1)
                                        .background(Color.secondary.opacity(0.1))
                                        .clipShape(Capsule())
                                }
                                Text("\(step.durationMs) ms")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                            if !step.summary.isEmpty {
                                Text(step.summary)
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                            if !step.arguments.isEmpty {
                                Text(formatArgs(step.arguments))
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                    .textSelection(.enabled)
                                    .lineLimit(3)
                            }
                        }
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.background)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                    }
                }
                .padding(8)
                .background(Color.secondary.opacity(0.07))
                .clipShape(RoundedRectangle(cornerRadius: 8))
            }

            if let prompt = entry.response.prompt {
                InlineAgentPromptView(prompt: prompt)
            }

            if !entry.response.output.isEmpty {
                let sections = groupedOutputSections(entry.response.output)
                if sections.count > 1 {
                    VStack(alignment: .leading, spacing: 12) {
                        ForEach(sections) { section in
                            VStack(alignment: .leading, spacing: 6) {
                                HStack(spacing: 5) {
                                    Image(systemName: section.icon)
                                        .font(.caption2)
                                        .foregroundStyle(section.color)
                                    Text("\(section.title) · \(section.items.count)")
                                        .font(.caption.weight(.semibold))
                                        .foregroundStyle(.secondary)
                                }
                                ForEach(section.items) { item in
                                    OutputItemCard(item: item)
                                }
                            }
                        }
                    }
                } else {
                    ForEach(entry.response.output) { item in
                        OutputItemCard(item: item)
                    }
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.05))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private struct OutputSection: Identifiable {
        let id: String
        let title: String
        let icon: String
        let color: Color
        let items: [OutputItem]
    }

    private func groupedOutputSections(_ items: [OutputItem]) -> [OutputSection] {
        let specs: [(key: String, title: String, icon: String, color: Color, match: (String) -> Bool)] = [
            ("calendar", "Calendar", "calendar", .teal, { $0 == "event_card" }),
            ("todo", "To-dos", "checkmark.square", .green, { $0 == "todo_card" }),
            ("reminder", "Reminders", "bell", .orange, { $0 == "reminder_card" }),
            ("library", "Library", "books.vertical", .blue, {
                $0 == "page_card" || $0 == "book_card" || $0 == "entity_list"
            }),
            ("results", "Results", "sparkles", .purple, {
                $0 == "calculation_result" || $0 == "command_snippet"
            })
        ]
        var sections: [OutputSection] = []
        for spec in specs {
            let matched = items.filter { spec.match($0.kind) }
            if !matched.isEmpty {
                sections.append(
                    OutputSection(
                        id: spec.key,
                        title: spec.title,
                        icon: spec.icon,
                        color: spec.color,
                        items: matched
                    )
                )
            }
        }
        return sections
    }

    private func agentColor(_ agentId: String) -> Color {
        switch agentId {
        case "main": return .blue
        case "library": return .indigo
        case "upsert": return .purple
        case "calendar": return .teal
        case "todo": return .green
        case "reminder": return .orange
        case "search": return .cyan
        case "math": return .pink
        default: return .secondary
        }
    }

    private func formatArgs(_ args: [String: JSONValue]) -> String {
        guard let data = try? JSONEncoder().encode(args),
              let str = String(data: data, encoding: .utf8) else {
            return ""
        }
        return str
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
                        .tint(
                            opt.id == "confirm_delete"
                                ? .red
                                : (opt.id == "cancel" ? .gray : .accentColor)
                        )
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

    private var humanSubtitle: String? {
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

    private var reminderTargetPointers: [String] {
        guard item.kind == "reminder_card" else { return [] }
        if case .reminder(let r) = liveEditable {
            return r.targets.map(\.pointer)
        }
        return item.meta["targets"]?.stringArray ?? []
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
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: iconAndColor.0)
                    .foregroundStyle(iconAndColor.1)
                Text(displayTitle)
                    .font(.headline)
                if let badge = nonActiveStatusBadge {
                    Text(badge.text)
                        .font(.caption2.bold())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(badge.color.opacity(0.18))
                        .foregroundStyle(badge.color)
                        .clipShape(Capsule())
                }
                Spacer()
                if item.meta["already_existed"]?.boolValue == true {
                    Text("Existing")
                        .font(.caption2)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.secondary.opacity(0.15))
                        .clipShape(Capsule())
                }
                if let editable = liveEditable {
                    Button {
                        editingItem = editable
                    } label: {
                        Image(systemName: "pencil")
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
                    }
                    .buttonStyle(.borderless)
                    .help("Copy content")
                }
            }

            if let subtitle = humanSubtitle {
                Label(subtitle, systemImage: "clock")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }

            if !reminderTargetPointers.isEmpty {
                let unlinkHandler: ((String) -> Void)? = {
                    if case .reminder(let r) = liveEditable {
                        return { targetPtr in
                            Task {
                                await appState.unlinkReminderTarget(
                                    reminderPointer: r.pointer,
                                    targetPointer: targetPtr
                                )
                            }
                        }
                    }
                    return nil
                }()
                TargetChipsView(pointers: reminderTargetPointers, onUnlink: unlinkHandler)
            }

            if let ptr = displayPointer {
                Button {
                    appState.jump(toPointer: ptr)
                } label: {
                    Text(ptr)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary.opacity(0.8))
                }
                .buttonStyle(.plain)
            }

            if item.kind == "calculation_result" && !displayBody.isEmpty {
                Text(displayBody)
                    .font(.title3.weight(.semibold))
                    .textSelection(.enabled)
            } else if isCodeLike && !displayBody.isEmpty {
                Text(displayBody)
                    .font(.body.monospaced())
                    .textSelection(.enabled)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.background)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
            } else if item.kind != "reminder_card" && !displayBody.isEmpty {
                Text(displayBody)
                    .font(.body)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        }
        .padding(12)
        .background(.background.opacity(0.8))
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(iconAndColor.1.opacity(0.25), lineWidth: 1)
        )
        .sheet(item: $editingItem) { target in
            EditableItemSheet(item: target)
        }
    }
}
