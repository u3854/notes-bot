import SwiftUI

struct PromptsBanner: View {
    @Environment(AppState.self) private var appState
    @State private var reschedulePrompt: PendingPromptRecord?
    @State private var rescheduleDate = Date().addingTimeInterval(3600)

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 12) {
                ForEach(appState.pendingPrompts) { prompt in
                    PromptCard(
                        prompt: prompt,
                        onSelect: { option in
                            if prompt.kind == "confirm_event_closure" && option.id == "reschedule" {
                                rescheduleDate = Date().addingTimeInterval(3600)
                                reschedulePrompt = prompt
                            } else {
                                Task {
                                    await appState.respondToPrompt(
                                        promptId: prompt.id,
                                        optionId: option.id
                                    )
                                }
                            }
                        }
                    )
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
        }
        .background(Color.orange.opacity(0.08))
        .sheet(item: $reschedulePrompt) { prompt in
            VStack(alignment: .leading, spacing: 14) {
                Text("Reschedule Event Occurrence")
                    .font(.headline)
                Text(prompt.message)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                DatePicker(
                    "New time",
                    selection: $rescheduleDate,
                    displayedComponents: [.date, .hourAndMinute]
                )
                HStack {
                    Spacer()
                    Button("Cancel") { reschedulePrompt = nil }
                    Button("Reschedule") {
                        let iso = DateFormatters.formatISO(rescheduleDate)
                        let pid = prompt.id
                        reschedulePrompt = nil
                        Task {
                            await appState.respondToPrompt(
                                promptId: pid,
                                optionId: "reschedule",
                                extra: ["rescheduled_to": .string(iso)]
                            )
                        }
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
            .padding(20)
            .frame(width: 380)
        }
    }
}

private struct PromptCard: View {
    let prompt: PendingPromptRecord
    let onSelect: (PromptOption) -> Void

    private var badge: (text: String, color: Color, icon: String) {
        switch prompt.kind {
        case "reminder_due":
            return (prompt.isRecurringReminder ? "Recurring Reminder" : "Reminder", .orange, "bell.badge")
        case "confirm_event_closure":
            return ("Event Check-in", .blue, "calendar.badge.clock")
        case "confirm_action":
            let action = prompt.payload["action"]?.stringValue ?? ""
            if action == "delete_page" {
                return ("Delete Confirmation", .red, "trash")
            }
            return ("Confirm Update", .purple, "questionmark.circle")
        default:
            return ("Action", .gray, "info.circle")
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: badge.icon)
                    .foregroundStyle(badge.color)
                Text(badge.text)
                    .font(.caption.bold())
                    .foregroundStyle(badge.color)
                Spacer()
            }

            Text(prompt.message)
                .font(.callout)
                .lineLimit(3)

            if !prompt.targetPointers.isEmpty {
                Text(prompt.targetPointers.joined(separator: ", "))
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            if !prompt.affectedBooks.isEmpty || !prompt.affectedReminders.isEmpty {
                let parts = [
                    prompt.affectedBooks.isEmpty ? nil : "Books: \(prompt.affectedBooks.count)",
                    prompt.affectedReminders.isEmpty ? nil : "Reminders: \(prompt.affectedReminders.count)"
                ].compactMap { $0 }
                Text(parts.joined(separator: " • "))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 8) {
                ForEach(prompt.options) { opt in
                    if opt.id == "confirm_delete" || opt.id == "stop" {
                        Button(opt.label, role: .destructive) { onSelect(opt) }
                            .buttonStyle(.borderedProminent)
                            .tint(.red)
                            .controlSize(.small)
                    } else if opt.id == "update" || opt.id == "complete" || opt.id == "close" {
                        Button(opt.label) { onSelect(opt) }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                    } else {
                        Button(opt.label) { onSelect(opt) }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                    }
                }
            }
        }
        .padding(10)
        .frame(width: 340, alignment: .leading)
        .background(.background)
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(badge.color.opacity(0.35), lineWidth: 1)
        )
    }
}
