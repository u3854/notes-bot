import SwiftUI

struct TodosView: View {
    @Environment(AppState.self) private var appState
    @State private var filterStatus = "open"
    @State private var quickTitle = ""
    @State private var quickShelf = ""
    @State private var editingTodo: TodoRecord?

    private var filteredTodos: [TodoRecord] {
        if filterStatus == "all" { return appState.todos }
        return appState.todos.filter { $0.status == filterStatus }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("To-dos").font(.title2.bold())
                Spacer()
                Picker("Status", selection: $filterStatus) {
                    Text("Open").tag("open")
                    Text("Done").tag("done")
                    Text("Cancelled").tag("cancelled")
                    Text("All").tag("all")
                }
                .pickerStyle(.segmented)
                .frame(width: 300)
            }
            .padding(14)

            Divider()

            // Quick add bar
            HStack(spacing: 8) {
                TextField("New to-do…", text: $quickTitle)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { addTodo() }

                Picker("Shelf", selection: $quickShelf) {
                    Text("Inbox").tag("")
                    ForEach(appState.shelves) { s in Text(s.name).tag(s.slug) }
                }
                .frame(width: 140)

                Button("Add") { addTodo() }
                    .buttonStyle(.borderedProminent)
                    .disabled(quickTitle.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            .padding(12)
            .background(.bar)

            Divider()

            if filteredTodos.isEmpty {
                ContentUnavailableView(
                    "No To-dos",
                    systemImage: "checklist",
                    description: Text("Add a task above or ask Command.")
                )
            } else {
                List {
                    ForEach(filteredTodos) { todo in
                        HStack(alignment: .top, spacing: 10) {
                            Button {
                                let next = todo.status == "done" ? "open" : "done"
                                Task {
                                    do {
                                        _ = try await appState.client.updateTodoStatus(
                                            pointer: todo.pointer,
                                            status: next
                                        )
                                        await appState.refreshDataOnly()
                                    } catch {
                                        appState.errorMessage = error.localizedDescription
                                    }
                                }
                            } label: {
                                Image(systemName: todo.status == "done" ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(todo.status == "done" ? .green : .secondary)
                                    .font(.title3)
                            }
                            .buttonStyle(.plain)

                            VStack(alignment: .leading, spacing: 2) {
                                Text(todo.title)
                                    .strikethrough(todo.status == "done")
                                    .fontWeight(.medium)
                                if !todo.notes.isEmpty {
                                    Text(todo.notes)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                HStack(spacing: 8) {
                                    Text(todo.pointer)
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(.secondary)
                                    if let due = todo.dueAt {
                                        Text("Due: \(DateFormatters.formatDisplay(due))")
                                            .font(.caption2)
                                            .foregroundStyle(.orange)
                                    }
                                }
                            }
                            Spacer()
                            Button {
                                editingTodo = todo
                            } label: {
                                Image(systemName: "pencil")
                            }
                            .buttonStyle(.borderless)
                            .help("Edit to-do")
                            Button(role: .destructive) {
                                Task {
                                    do {
                                        try await appState.client.deleteTodo(pointer: todo.pointer)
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
                        .contextMenu {
                            Button("Edit To-do…") {
                                editingTodo = todo
                            }
                        }
                    }
                }
            }
        }
        .sheet(item: $editingTodo) { todo in
            EditTodoSheet(todo: todo)
        }
    }

    private func addTodo() {
        let title = quickTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty else { return }
        quickTitle = ""
        let shelf = quickShelf.isEmpty ? nil : quickShelf
        Task {
            do {
                _ = try await appState.client.createTodo(title: title, shelf: shelf)
                await appState.refreshDataOnly()
            } catch {
                appState.errorMessage = error.localizedDescription
            }
        }
    }
}
