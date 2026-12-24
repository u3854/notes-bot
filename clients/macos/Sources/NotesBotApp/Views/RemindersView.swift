import SwiftUI

struct RemindersView: View {
    @Environment(AppState.self) private var appState
    @State private var showNewReminderSheet = false
    @State private var editingReminder: ReminderRecord?
    @State private var selectedReminderId: String?
    @State private var filterMode = "active"

    private var filteredReminders: [ReminderRecord] {
        switch filterMode {
        case "active":
            return appState.reminders.filter { $0.status == "active" || $0.status == "triggered" }
        case "archived":
            return appState.reminders.filter { $0.status == "completed" || $0.status == "dismissed" }
        default:
            return appState.reminders
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                VStack(alignment: .leading) {
                    Text("Reminders").font(.title2.bold())
                    Text("Deterministic scheduler fires alerts automatically (zero LLM calls).")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Picker("Filter", selection: $filterMode) {
                    Text("Active").tag("active")
                    Text("Archived").tag("archived")
                    Text("All").tag("all")
                }
                .pickerStyle(.segmented)
                .frame(width: 220)
                Button { showNewReminderSheet = true } label: {
                    Label("Reminder", systemImage: "plus")
                }
                .buttonStyle(.borderedProminent)
            }
            .padding(14)

            Divider()

            if filteredReminders.isEmpty {
                ContentUnavailableView(
                    filterMode == "active" ? "No Active Reminders" : (filterMode == "archived" ? "No Archived Reminders" : "No Reminders"),
                    systemImage: "bell",
                    description: Text(
                        filterMode == "active"
                            ? "Completed and dismissed reminders are under Archived."
                            : "Reminders can point to 0 or more pages, books, events, or to-dos."
                    )
                )
            } else {
                List {
                    ForEach(filteredReminders) { rem in
                        HStack(alignment: .top) {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack(spacing: 6) {
                                    Text(rem.message).fontWeight(.medium)
                                    Text(rem.status)
                                        .font(.caption2.bold())
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(statusColor(rem.status).opacity(0.2))
                                        .foregroundStyle(statusColor(rem.status))
                                        .clipShape(Capsule())
                                    if let rec = rem.recurrence {
                                        Text("\(rec.freq) (×\(rec.interval))")
                                            .font(.caption2)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(Color.purple.opacity(0.2))
                                            .foregroundStyle(.purple)
                                            .clipShape(Capsule())
                                    }
                                }
                                Text("Triggers: \(DateFormatters.formatDisplay(rem.triggerAt))")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                if !rem.targets.isEmpty {
                                    TargetChipsView(
                                        pointers: rem.targets.map(\.pointer),
                                        onUnlink: { targetPtr in
                                            Task {
                                                await appState.unlinkReminderTarget(
                                                    reminderPointer: rem.pointer,
                                                    targetPointer: targetPtr
                                                )
                                            }
                                        }
                                    )
                                }
                                Text(rem.pointer)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            if rem.status == "active" || rem.status == "triggered" {
                                Button("Dismiss") {
                                    Task {
                                        do {
                                            _ = try await appState.client.updateReminderStatus(
                                                pointer: rem.pointer,
                                                status: "dismissed"
                                            )
                                            await appState.refreshDataOnly()
                                        } catch {
                                            appState.errorMessage = error.localizedDescription
                                        }
                                    }
                                }
                                .controlSize(.small)
                            }
                            Button {
                                editingReminder = rem
                            } label: {
                                Image(systemName: "pencil")
                            }
                            .buttonStyle(.borderless)
                            .help("Edit reminder")
                            Button(role: .destructive) {
                                Task {
                                    do {
                                        try await appState.client.deleteReminder(pointer: rem.pointer)
                                        await appState.refreshDataOnly()
                                    } catch {
                                        appState.errorMessage = error.localizedDescription
                                    }
                                }
                            } label: {
                                Image(systemName: "trash")
                            }
                            .buttonStyle(.borderless)
                        }
                        .padding(.vertical, 4)
                        .padding(.horizontal, 6)
                        .background(
                            RoundedRectangle(cornerRadius: 6)
                                .fill(selectedReminderId == rem.id ? Color.accentColor.opacity(0.12) : .clear)
                        )
                        .contentShape(Rectangle())
                        .onTapGesture {
                            selectedReminderId = rem.id
                        }
                        .contextMenu {
                            Button("Edit Reminder…") {
                                editingReminder = rem
                            }
                        }
                    }
                }
            }
        }
        .sheet(isPresented: $showNewReminderSheet) {
            NewReminderSheet()
        }
        .sheet(item: $editingReminder) { rem in
            EditReminderSheet(reminder: rem)
        }
        .onAppear { applyPendingSelection() }
        .onChange(of: appState.pendingSelectedPointer) { _, _ in applyPendingSelection() }
    }

    private func applyPendingSelection() {
        guard let raw = appState.pendingSelectedPointer else { return }
        let target = appState.canonicalPointer(for: raw)
        if target.hasPrefix("rem:"), let rem = appState.liveReminder(for: target) {
            let isArchived = rem.status == "completed" || rem.status == "dismissed"
            if filterMode == "active" && isArchived {
                filterMode = "archived"
            } else if filterMode == "archived" && !isArchived {
                filterMode = "active"
            }
            selectedReminderId = rem.id
            appState.pendingSelectedPointer = nil
        }
    }

    private func statusColor(_ status: String) -> Color {
        switch status {
        case "active": return .blue
        case "triggered": return .orange
        case "completed": return .green
        default: return .gray
        }
    }
}

private struct NewReminderSheet: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss

    @State private var message = ""
    @State private var triggerDate = Date().addingTimeInterval(3600)
    @State private var targetsText = ""
    @State private var isRecurring = false
    @State private var freq = "daily"
    @State private var interval = 1

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("New Reminder").font(.headline)
            TextField("Message", text: $message)
            DatePicker("Trigger at", selection: $triggerDate, displayedComponents: [.date, .hourAndMinute])
            TextField("Target pointers (comma separated, optional)", text: $targetsText)
            Toggle("Recurring", isOn: $isRecurring)
            if isRecurring {
                HStack {
                    Picker("Frequency", selection: $freq) {
                        Text("Daily").tag("daily")
                        Text("Weekly").tag("weekly")
                        Text("Monthly").tag("monthly")
                        Text("Yearly").tag("yearly")
                    }
                    Stepper("Every \(interval)", value: $interval, in: 1...30)
                }
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Create") {
                    let targets = targetsText
                        .split(separator: ",")
                        .map { $0.trimmingCharacters(in: .whitespaces) }
                        .filter { !$0.isEmpty }
                    let rule = isRecurring ? RecurrenceRule(freq: freq, interval: interval) : nil
                    Task {
                        do {
                            _ = try await appState.client.createReminder(
                                message: message,
                                triggerAt: DateFormatters.formatISO(triggerDate),
                                recurrence: rule,
                                targets: targets
                            )
                            await appState.refreshDataOnly()
                            dismiss()
                        } catch {
                            appState.errorMessage = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(message.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 440)
    }
}
