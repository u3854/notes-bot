import SwiftUI

struct CalendarView: View {
    @Environment(AppState.self) private var appState
    @State private var showNewEventSheet = false
    @State private var editingEvent: EventRecord?
    @State private var selectedEventId: String?
    @State private var occurrences: [EventOccurrenceRecord] = []

    var body: some View {
        HSplitView {
            VStack(spacing: 0) {
                HStack {
                    VStack(alignment: .leading) {
                        Text("Calendar Events").font(.title2.bold())
                        Text("User-input driven only (no reminders built in).")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button { showNewEventSheet = true } label: {
                        Label("Event", systemImage: "plus")
                    }
                    .buttonStyle(.borderedProminent)
                }
                .padding(14)
                Divider()

                List(appState.events, selection: $selectedEventId) { ev in
                    VStack(alignment: .leading, spacing: 3) {
                        HStack {
                            Text(ev.title).fontWeight(.medium)
                            Spacer()
                            if let rec = ev.recurrence {
                                Text("\(rec.freq) (×\(rec.interval))")
                                    .font(.caption2)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Color.teal.opacity(0.2))
                                    .clipShape(Capsule())
                            }
                        }
                        Text(DateFormatters.formatDisplay(ev.startAt))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Text(ev.pointer)
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                    }
                    .tag(Optional(ev.id))
                    .contextMenu {
                        Button("Edit Event…") {
                            editingEvent = ev
                        }
                    }
                }
                .onChange(of: selectedEventId) { _, newId in
                    if let ev = appState.events.first(where: { $0.id == newId }) {
                        Task { await loadOccurrences(for: ev.pointer) }
                    } else {
                        occurrences = []
                    }
                }
            }
            .frame(minWidth: 340, idealWidth: 420)

            Group {
                if let ev = appState.events.first(where: { $0.id == selectedEventId }) {
                    EventDetailPane(event: ev, occurrences: occurrences) {
                        editingEvent = ev
                    } onRefreshOccurrences: {
                        Task { await loadOccurrences(for: ev.pointer) }
                    } onDeleted: {
                        selectedEventId = nil
                        occurrences = []
                    }
                } else {
                    ContentUnavailableView(
                        "Select an Event",
                        systemImage: "calendar",
                        description: Text("Add events directly or via Command.")
                    )
                }
            }
            .frame(minWidth: 320, maxWidth: .infinity, maxHeight: .infinity)
        }
        .sheet(isPresented: $showNewEventSheet) {
            NewEventSheet()
        }
        .sheet(item: $editingEvent) { ev in
            EditEventSheet(event: ev)
        }
        .onAppear { applyPendingSelection() }
        .onChange(of: appState.pendingSelectedPointer) { _, _ in applyPendingSelection() }
    }

    private func applyPendingSelection() {
        guard let raw = appState.pendingSelectedPointer else { return }
        let target = appState.canonicalPointer(for: raw)
        if target.hasPrefix("event:"), let ev = appState.liveEvent(for: target) {
            selectedEventId = ev.id
            appState.pendingSelectedPointer = nil
        }
    }

    private func loadOccurrences(for pointer: String) async {
        do {
            occurrences = try await appState.client.listOccurrences(eventPointer: pointer)
        } catch {
            appState.errorMessage = error.localizedDescription
        }
    }
}

private struct EventDetailPane: View {
    @Environment(AppState.self) private var appState
    let event: EventRecord
    let occurrences: [EventOccurrenceRecord]
    let onEdit: () -> Void
    let onRefreshOccurrences: () -> Void
    let onDeleted: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                VStack(alignment: .leading) {
                    Text(event.title).font(.title2.bold())
                    Text(event.pointer).font(.caption.monospaced()).foregroundStyle(.secondary)
                }
                Spacer()
                Button {
                    onEdit()
                } label: {
                    Label("Edit", systemImage: "pencil")
                }
                .buttonStyle(.bordered)
                Button("Delete", role: .destructive) {
                    Task {
                        do {
                            try await appState.client.deleteEvent(pointer: event.pointer)
                            onDeleted()
                            await appState.refreshDataOnly()
                        } catch {
                            appState.errorMessage = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.bordered)
            }

            Text("Starts: \(DateFormatters.formatDisplay(event.startAt))")
            if let end = event.endAt {
                Text("Ends: \(DateFormatters.formatDisplay(end))")
            }
            if !event.description.isEmpty {
                Text(event.description).foregroundStyle(.secondary)
            }
            if let rec = event.recurrence {
                Text("Recurrence: every \(rec.interval) \(rec.freq)")
                    .font(.callout)
            }

            Divider()
            Text("Occurrences").font(.headline)

            if occurrences.isEmpty {
                Text("No tracked occurrences yet.").font(.callout).foregroundStyle(.secondary)
            } else {
                List(occurrences) { occ in
                    HStack {
                        VStack(alignment: .leading) {
                            Text(DateFormatters.formatDisplay(occ.scheduledStart))
                            Text(occ.status)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if occ.status == "pending" || occ.status == "awaiting_closure" {
                            Button("Close") {
                                Task {
                                    do {
                                        _ = try await appState.client.resolveOccurrence(
                                            occurrenceId: occ.id,
                                            action: "closed"
                                        )
                                        onRefreshOccurrences()
                                        await appState.refreshDataOnly()
                                    } catch {
                                        appState.errorMessage = error.localizedDescription
                                    }
                                }
                            }
                            .controlSize(.small)
                            Button("Skip") {
                                Task {
                                    do {
                                        _ = try await appState.client.resolveOccurrence(
                                            occurrenceId: occ.id,
                                            action: "skipped"
                                        )
                                        onRefreshOccurrences()
                                        await appState.refreshDataOnly()
                                    } catch {
                                        appState.errorMessage = error.localizedDescription
                                    }
                                }
                            }
                            .controlSize(.small)
                        }
                    }
                }
            }
            Spacer()
        }
        .padding(16)
    }
}

private struct NewEventSheet: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss

    @State private var title = ""
    @State private var description = ""
    @State private var startDate = Date().addingTimeInterval(3600)
    @State private var isRecurring = false
    @State private var freq = "daily"
    @State private var interval = 1

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("New Calendar Event").font(.headline)
            TextField("Title", text: $title)
            TextField("Description (optional)", text: $description)
            DatePicker("Start", selection: $startDate, displayedComponents: [.date, .hourAndMinute])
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
                    let rule = isRecurring ? RecurrenceRule(freq: freq, interval: interval) : nil
                    Task {
                        do {
                            _ = try await appState.client.createEvent(
                                title: title,
                                startAt: DateFormatters.formatISO(startDate),
                                description: description,
                                recurrence: rule
                            )
                            await appState.refreshDataOnly()
                            dismiss()
                        } catch {
                            appState.errorMessage = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(title.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 420)
    }
}
