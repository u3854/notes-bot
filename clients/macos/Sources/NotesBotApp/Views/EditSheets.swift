import SwiftUI

enum EditableItem: Identifiable, Hashable {
    case page(PageRecord)
    case event(EventRecord)
    case todo(TodoRecord)
    case reminder(ReminderRecord)

    var id: String {
        switch self {
        case .page(let p): return "page|\(p.id)"
        case .event(let e): return "event|\(e.id)"
        case .todo(let t): return "todo|\(t.id)"
        case .reminder(let r): return "rem|\(r.id)"
        }
    }
}

struct EditableItemSheet: View {
    let item: EditableItem

    var body: some View {
        switch item {
        case .page(let page):
            EditPageSheet(page: page)
        case .event(let event):
            EditEventSheet(event: event)
        case .todo(let todo):
            EditTodoSheet(todo: todo)
        case .reminder(let reminder):
            EditReminderSheet(reminder: reminder)
        }
    }
}

private struct RecurrenceEditorSection: View {
    @Binding var isRecurring: Bool
    @Binding var freq: String
    @Binding var interval: Int

    var body: some View {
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
    }
}

private func parseCommaSeparated(_ raw: String) -> [String] {
    raw.split(separator: ",")
        .map { $0.trimmingCharacters(in: .whitespaces) }
        .filter { !$0.isEmpty }
}

// MARK: - Edit Page

struct EditPageSheet: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    let page: PageRecord

    @State private var title = ""
    @State private var shelfSlug = ""
    @State private var tagsText = ""
    @State private var bodyText = ""
    @State private var isSaving = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Edit Page").font(.headline)
            Text(page.pointer)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)

            Picker("Shelf", selection: $shelfSlug) {
                ForEach(appState.shelves) { s in
                    Text(s.name).tag(s.slug)
                }
            }
            TextField("Title", text: $title)
                .textFieldStyle(.roundedBorder)
            TextField("Tags (comma separated)", text: $tagsText)
                .textFieldStyle(.roundedBorder)
            TextEditor(text: $bodyText)
                .font(.body.monospaced())
                .frame(height: 180)
                .padding(4)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.25)))

            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                    .disabled(isSaving)
                Button(isSaving ? "Saving…" : "Save") {
                    Task { await save() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(
                    isSaving
                    || title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    || shelfSlug.isEmpty
                )
            }
        }
        .padding(20)
        .frame(width: 480)
        .onAppear {
            title = page.title
            shelfSlug = page.shelfSlug
            tagsText = page.tags.joined(separator: ", ")
            bodyText = page.body
        }
    }

    private func save() async {
        isSaving = true
        defer { isSaving = false }
        let tags = parseCommaSeparated(tagsText)
        do {
            let updated = try await appState.client.updatePage(
                pointer: page.pointer,
                title: title,
                body: bodyText,
                tags: tags,
                shelf: shelfSlug
            )
            appState.recordPointerAlias(from: page.pointer, to: updated.pointer)
            appState.statusBanner = "Page saved."
            await appState.refreshDataOnly()
            dismiss()
        } catch {
            appState.errorMessage = error.localizedDescription
        }
    }
}

// MARK: - Edit Event

struct EditEventSheet: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    let event: EventRecord

    @State private var title = ""
    @State private var description = ""
    @State private var startDate = Date()
    @State private var hasEndDate = false
    @State private var endDate = Date()
    @State private var isRecurring = false
    @State private var freq = "daily"
    @State private var interval = 1
    @State private var tagsText = ""
    @State private var shelfSlug = ""
    @State private var isSaving = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Edit Calendar Event").font(.headline)
            Text(event.pointer)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)

            TextField("Title", text: $title)
                .textFieldStyle(.roundedBorder)
            TextField("Description (optional)", text: $description)
                .textFieldStyle(.roundedBorder)
            DatePicker("Start", selection: $startDate, displayedComponents: [.date, .hourAndMinute])
            Toggle("Set end time", isOn: $hasEndDate)
            if hasEndDate {
                DatePicker("End", selection: $endDate, displayedComponents: [.date, .hourAndMinute])
            }
            RecurrenceEditorSection(isRecurring: $isRecurring, freq: $freq, interval: $interval)
            Picker("Shelf", selection: $shelfSlug) {
                Text("None").tag("")
                ForEach(appState.shelves) { s in
                    Text(s.name).tag(s.slug)
                }
            }
            TextField("Tags (comma separated)", text: $tagsText)
                .textFieldStyle(.roundedBorder)

            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                    .disabled(isSaving)
                Button(isSaving ? "Saving…" : "Save") {
                    Task { await save() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(
                    isSaving || title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                )
            }
        }
        .padding(20)
        .frame(width: 440)
        .onAppear {
            title = event.title
            description = event.description
            startDate = DateFormatters.parse(event.startAt) ?? Date()
            if let parsedEnd = DateFormatters.parse(event.endAt) {
                hasEndDate = true
                endDate = parsedEnd
            } else {
                hasEndDate = false
                endDate = startDate.addingTimeInterval(3600)
            }
            if let rec = event.recurrence {
                isRecurring = true
                freq = rec.freq
                interval = max(1, rec.interval)
            } else {
                isRecurring = false
            }
            tagsText = event.tags.joined(separator: ", ")
            shelfSlug = event.shelfSlug ?? ""
        }
    }

    private func save() async {
        isSaving = true
        defer { isSaving = false }
        let rule = isRecurring
            ? RecurrenceRule(
                freq: freq,
                interval: interval,
                byweekday: event.recurrence?.byweekday,
                until: event.recurrence?.until
            )
            : nil
        let clearRecurrence = !isRecurring && event.recurrence != nil
        let clearEndAt = !hasEndDate && event.endAt != nil
        do {
            let updated = try await appState.client.updateEvent(
                pointer: event.pointer,
                title: title,
                description: description,
                startAt: DateFormatters.formatISO(startDate),
                endAt: hasEndDate ? DateFormatters.formatISO(endDate) : nil,
                clearEndAt: clearEndAt,
                recurrence: rule,
                clearRecurrence: clearRecurrence,
                tags: parseCommaSeparated(tagsText),
                shelf: shelfSlug
            )
            appState.recordPointerAlias(from: event.pointer, to: updated.pointer)
            appState.statusBanner = "Event saved."
            await appState.refreshDataOnly()
            dismiss()
        } catch {
            appState.errorMessage = error.localizedDescription
        }
    }
}

// MARK: - Edit To-do

struct EditTodoSheet: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    let todo: TodoRecord

    @State private var title = ""
    @State private var notes = ""
    @State private var status = "open"
    @State private var hasDueDate = false
    @State private var dueDate = Date()
    @State private var shelfSlug = ""
    @State private var tagsText = ""
    @State private var isSaving = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Edit To-do").font(.headline)
            Text(todo.pointer)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)

            TextField("Title", text: $title)
                .textFieldStyle(.roundedBorder)
            Picker("Status", selection: $status) {
                Text("Open").tag("open")
                Text("Done").tag("done")
                Text("Cancelled").tag("cancelled")
            }
            .pickerStyle(.segmented)

            Toggle("Set due date", isOn: $hasDueDate)
            if hasDueDate {
                DatePicker("Due", selection: $dueDate, displayedComponents: [.date, .hourAndMinute])
            }
            Picker("Shelf", selection: $shelfSlug) {
                Text("Inbox").tag("")
                ForEach(appState.shelves) { s in
                    Text(s.name).tag(s.slug)
                }
            }
            TextField("Tags (comma separated)", text: $tagsText)
                .textFieldStyle(.roundedBorder)
            TextEditor(text: $notes)
                .font(.body)
                .frame(height: 110)
                .padding(4)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.25)))

            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                    .disabled(isSaving)
                Button(isSaving ? "Saving…" : "Save") {
                    Task { await save() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(
                    isSaving || title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                )
            }
        }
        .padding(20)
        .frame(width: 440)
        .onAppear {
            title = todo.title
            notes = todo.notes
            status = todo.status
            if let parsedDue = DateFormatters.parse(todo.dueAt) {
                hasDueDate = true
                dueDate = parsedDue
            } else {
                hasDueDate = false
                dueDate = Date().addingTimeInterval(3600)
            }
            shelfSlug = todo.shelfSlug ?? ""
            tagsText = todo.tags.joined(separator: ", ")
        }
    }

    private func save() async {
        isSaving = true
        defer { isSaving = false }
        let clearDueAt = !hasDueDate && todo.dueAt != nil
        do {
            let updated = try await appState.client.updateTodo(
                pointer: todo.pointer,
                title: title,
                notes: notes,
                status: status,
                dueAt: hasDueDate ? DateFormatters.formatISO(dueDate) : nil,
                clearDueAt: clearDueAt,
                shelf: shelfSlug,
                tags: parseCommaSeparated(tagsText)
            )
            appState.recordPointerAlias(from: todo.pointer, to: updated.pointer)
            appState.statusBanner = "To-do saved."
            await appState.refreshDataOnly()
            dismiss()
        } catch {
            appState.errorMessage = error.localizedDescription
        }
    }
}

// MARK: - Edit Reminder

struct EditReminderSheet: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    let reminder: ReminderRecord

    @State private var message = ""
    @State private var triggerDate = Date()
    @State private var status = "active"
    @State private var targetsText = ""
    @State private var isRecurring = false
    @State private var freq = "daily"
    @State private var interval = 1
    @State private var isSaving = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Edit Reminder").font(.headline)
            Text(reminder.pointer)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)

            TextField("Message", text: $message)
                .textFieldStyle(.roundedBorder)
            DatePicker("Trigger at", selection: $triggerDate, displayedComponents: [.date, .hourAndMinute])
            Picker("Status", selection: $status) {
                Text("Active").tag("active")
                Text("Triggered").tag("triggered")
                Text("Completed").tag("completed")
                Text("Dismissed").tag("dismissed")
            }
            TextField("Target pointers (comma separated, optional)", text: $targetsText)
                .textFieldStyle(.roundedBorder)
            RecurrenceEditorSection(isRecurring: $isRecurring, freq: $freq, interval: $interval)

            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                    .disabled(isSaving)
                Button(isSaving ? "Saving…" : "Save") {
                    Task { await save() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(
                    isSaving || message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                )
            }
        }
        .padding(20)
        .frame(width: 440)
        .onAppear {
            message = reminder.message
            triggerDate = DateFormatters.parse(reminder.triggerAt) ?? Date()
            status = reminder.status
            targetsText = reminder.targets.map(\.pointer).joined(separator: ", ")
            if let rec = reminder.recurrence {
                isRecurring = true
                freq = rec.freq
                interval = max(1, rec.interval)
            } else {
                isRecurring = false
            }
        }
    }

    private func save() async {
        isSaving = true
        defer { isSaving = false }
        let rule = isRecurring
            ? RecurrenceRule(
                freq: freq,
                interval: interval,
                byweekday: reminder.recurrence?.byweekday,
                until: reminder.recurrence?.until
            )
            : nil
        let clearRecurrence = !isRecurring && reminder.recurrence != nil
        do {
            let updated = try await appState.client.updateReminder(
                pointer: reminder.pointer,
                message: message,
                triggerAt: DateFormatters.formatISO(triggerDate),
                recurrence: rule,
                clearRecurrence: clearRecurrence,
                status: status,
                targets: parseCommaSeparated(targetsText)
            )
            appState.recordPointerAlias(from: reminder.pointer, to: updated.pointer)
            appState.statusBanner = "Reminder saved."
            await appState.refreshDataOnly()
            dismiss()
        } catch {
            appState.errorMessage = error.localizedDescription
        }
    }
}
