import SwiftUI

struct LibraryView: View {
    @Environment(AppState.self) private var appState
    @State private var selectedShelfSlug: String?
    @State private var selectedPageId: String?
    @State private var selectedBookId: String?

    @State private var showNewShelfSheet = false
    @State private var editingShelf: ShelfRecord?
    @State private var showNewPageSheet = false
    @State private var showNewBookSheet = false

    private var selectedShelf: ShelfRecord? {
        guard let slug = selectedShelfSlug else { return nil }
        return appState.shelves.first(where: { $0.slug == slug })
    }

    private var filteredPages: [PageRecord] {
        guard let slug = selectedShelfSlug else { return appState.pages }
        return appState.pages.filter { $0.shelfSlug == slug }
    }

    private var filteredBooks: [BookRecord] {
        guard let slug = selectedShelfSlug else { return appState.books }
        return appState.books.filter { $0.shelfSlug == slug }
    }

    var body: some View {
        HSplitView {
            // Shelves column (user-only editable)
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    Text("Shelves")
                        .font(.headline)
                    Spacer()
                    if let shelf = selectedShelf {
                        Button { editingShelf = shelf } label: {
                            Image(systemName: "pencil")
                        }
                        .buttonStyle(.borderless)
                        .help("Edit selected shelf")
                    }
                    Button { showNewShelfSheet = true } label: {
                        Image(systemName: "plus")
                    }
                    .buttonStyle(.borderless)
                    .help("Create shelf (user-only)")
                }
                .padding(10)
                Divider()

                List(selection: $selectedShelfSlug) {
                    Text("All Shelves")
                        .tag(String?.none)
                    ForEach(appState.shelves) { shelf in
                        HStack {
                            VStack(alignment: .leading) {
                                Text(shelf.name)
                                Text(shelf.pointer)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                        }
                        .tag(Optional(shelf.slug))
                        .contextMenu {
                            Button("Edit Shelf…") {
                                editingShelf = shelf
                            }
                            Divider()
                            Button("Delete Shelf", role: .destructive) {
                                Task { await deleteShelf(shelf) }
                            }
                        }
                    }
                }
            }
            .frame(minWidth: 180, idealWidth: 210, maxWidth: 260)

            // Pages & Books list column
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    Text("Pages & Books")
                        .font(.headline)
                    Spacer()
                    Button { showNewBookSheet = true } label: {
                        Label("Book", systemImage: "book.closed")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(appState.shelves.isEmpty)

                    Button { showNewPageSheet = true } label: {
                        Label("Page", systemImage: "plus")
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(appState.shelves.isEmpty)
                }
                .padding(10)
                Divider()

                List {
                    if !filteredBooks.isEmpty {
                        Section("Books (curated pointer lists)") {
                            ForEach(filteredBooks) { book in
                                Button {
                                    selectedPageId = nil
                                    selectedBookId = book.id
                                } label: {
                                    HStack {
                                        Image(systemName: "book.closed.fill")
                                            .foregroundStyle(.indigo)
                                        VStack(alignment: .leading) {
                                            Text(book.title)
                                            Text("\(book.pages.count) pages • \(book.pointer)")
                                                .font(.caption2.monospaced())
                                                .foregroundStyle(.secondary)
                                        }
                                        Spacer()
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .listRowBackground(
                                    selectedBookId == book.id ? Color.accentColor.opacity(0.15) : Color.clear
                                )
                            }
                        }
                    }

                    Section("Pages") {
                        ForEach(filteredPages) { page in
                            Button {
                                selectedBookId = nil
                                selectedPageId = page.id
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(page.title)
                                        .fontWeight(.medium)
                                    Text(page.pointer)
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(.secondary)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .listRowBackground(
                                selectedPageId == page.id ? Color.accentColor.opacity(0.15) : Color.clear
                            )
                        }
                    }
                }
            }
            .frame(minWidth: 260, idealWidth: 310, maxWidth: 400)

            // Detail inspector column
            Group {
                if let pageId = selectedPageId,
                   let page = appState.pages.first(where: { $0.id == pageId }) {
                    PageDetailEditor(page: page) {
                        selectedPageId = nil
                    }
                } else if let bookId = selectedBookId,
                          let book = appState.books.first(where: { $0.id == bookId }) {
                    BookDetailView(book: book) {
                        selectedBookId = nil
                    }
                } else {
                    ContentUnavailableView(
                        "Select a Page or Book",
                        systemImage: "books.vertical",
                        description: Text("Shelves are user-managed only; Books store pointers to Pages.")
                    )
                }
            }
            .frame(minWidth: 320, maxWidth: .infinity, maxHeight: .infinity)
        }
        .sheet(isPresented: $showNewShelfSheet) {
            NewShelfSheet()
        }
        .sheet(item: $editingShelf) { shelf in
            EditShelfSheet(shelf: shelf)
        }
        .sheet(isPresented: $showNewPageSheet) {
            NewPageSheet(defaultShelf: selectedShelfSlug ?? appState.shelves.first?.slug ?? "")
        }
        .sheet(isPresented: $showNewBookSheet) {
            NewBookSheet(defaultShelf: selectedShelfSlug ?? appState.shelves.first?.slug ?? "")
        }
        .onAppear { applyPendingSelection() }
        .onChange(of: appState.pendingSelectedPointer) { _, _ in applyPendingSelection() }
    }

    private func applyPendingSelection() {
        guard let raw = appState.pendingSelectedPointer else { return }
        let target = appState.canonicalPointer(for: raw)
        if target.hasPrefix("page:"), let page = appState.livePage(for: target) {
            if let slug = selectedShelfSlug, slug != page.shelfSlug {
                selectedShelfSlug = nil
            }
            selectedBookId = nil
            selectedPageId = page.id
            appState.pendingSelectedPointer = nil
        } else if target.hasPrefix("book:"),
                  let book = appState.books.first(where: { $0.pointer == target }) {
            if let slug = selectedShelfSlug, slug != book.shelfSlug {
                selectedShelfSlug = nil
            }
            selectedPageId = nil
            selectedBookId = book.id
            appState.pendingSelectedPointer = nil
        } else if target.hasPrefix("shelf:"),
                  let shelf = appState.shelves.first(where: { $0.pointer == target }) {
            selectedShelfSlug = shelf.slug
            appState.pendingSelectedPointer = nil
        }
    }

    private func deleteShelf(_ shelf: ShelfRecord) async {
        do {
            try await appState.client.deleteShelf(pointer: shelf.pointer)
            if selectedShelfSlug == shelf.slug { selectedShelfSlug = nil }
            await appState.refreshDataOnly()
        } catch {
            appState.errorMessage = error.localizedDescription
        }
    }
}

private struct PageDetailEditor: View {
    @Environment(AppState.self) private var appState
    let page: PageRecord
    let onDeleted: () -> Void

    @State private var title = ""
    @State private var shelfSlug = ""
    @State private var bodyText = ""
    @State private var tagsText = ""
    @State private var showDeleteConfirm = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(page.pointer)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Delete", role: .destructive) { showDeleteConfirm = true }
                    .buttonStyle(.bordered)
                Button("Save") { Task { await save() } }
                    .buttonStyle(.borderedProminent)
            }

            Picker("Shelf", selection: $shelfSlug) {
                ForEach(appState.shelves) { s in
                    Text(s.name).tag(s.slug)
                }
            }

            TextField("Title", text: $title)
                .font(.title3.bold())
                .textFieldStyle(.roundedBorder)

            TextField("Tags (comma separated)", text: $tagsText)
                .textFieldStyle(.roundedBorder)

            if !page.bookPointers.isEmpty {
                Text("In books: \(page.bookPointers.joined(separator: ", "))")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            TextEditor(text: $bodyText)
                .font(.body.monospaced())
                .padding(4)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.25)))
        }
        .padding(16)
        .onAppear { sync() }
        .onChange(of: page.id) { _, _ in sync() }
        .onChange(of: page.version) { _, _ in sync() }
        .confirmationDialog("Delete '\(page.title)'?", isPresented: $showDeleteConfirm) {
            Button("Delete Page", role: .destructive) {
                Task {
                    do {
                        try await appState.client.deletePage(pointer: page.pointer)
                        onDeleted()
                        await appState.refreshDataOnly()
                    } catch {
                        appState.errorMessage = error.localizedDescription
                    }
                }
            }
            Button("Cancel", role: .cancel) {}
        }
    }

    private func sync() {
        title = page.title
        shelfSlug = page.shelfSlug
        bodyText = page.body
        tagsText = page.tags.joined(separator: ", ")
    }

    private func save() async {
        let tags = tagsText
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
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
        } catch {
            appState.errorMessage = error.localizedDescription
        }
    }
}

private struct BookDetailView: View {
    @Environment(AppState.self) private var appState
    let book: BookRecord
    let onDeleted: () -> Void

    @State private var selectedPageToLink = ""
    @State private var allowCrossShelf = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                VStack(alignment: .leading) {
                    Text(book.title)
                        .font(.title2.bold())
                    Text(book.pointer)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Delete Book", role: .destructive) {
                    Task {
                        do {
                            try await appState.client.deleteBook(pointer: book.pointer)
                            onDeleted()
                            await appState.refreshDataOnly()
                        } catch {
                            appState.errorMessage = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.bordered)
            }

            if !book.description.isEmpty {
                Text(book.description)
                    .foregroundStyle(.secondary)
            }

            Divider()

            List {
                ForEach(book.pages) { ref in
                    HStack {
                        VStack(alignment: .leading) {
                            HStack(spacing: 6) {
                                Text(ref.title)
                                if ref.isCrossShelf {
                                    Text("Cross-shelf: \(ref.shelfSlug)")
                                        .font(.caption2.bold())
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(Color.orange.opacity(0.2))
                                        .foregroundStyle(.orange)
                                        .clipShape(Capsule())
                                }
                            }
                            Text(ref.pointer)
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button("Unlink") {
                            Task {
                                do {
                                    _ = try await appState.client.unlinkPageFromBook(
                                        bookPointer: book.pointer,
                                        pagePointer: ref.pointer
                                    )
                                    await appState.refreshDataOnly()
                                } catch {
                                    appState.errorMessage = error.localizedDescription
                                }
                            }
                        }
                        .buttonStyle(.borderless)
                    }
                }
            }

            HStack {
                Picker("Link page", selection: $selectedPageToLink) {
                    Text("Choose page…").tag("")
                    ForEach(appState.pages) { pg in
                        Text("\(pg.title) (\(pg.shelfSlug))").tag(pg.pointer)
                    }
                }
                Toggle("Allow cross-shelf", isOn: $allowCrossShelf)
                Button("Link") {
                    guard !selectedPageToLink.isEmpty else { return }
                    let target = selectedPageToLink
                    Task {
                        do {
                            _ = try await appState.client.linkPageToBook(
                                bookPointer: book.pointer,
                                pagePointer: target,
                                allowCrossShelf: allowCrossShelf
                            )
                            selectedPageToLink = ""
                            await appState.refreshDataOnly()
                        } catch {
                            appState.errorMessage = error.localizedDescription
                        }
                    }
                }
                .disabled(selectedPageToLink.isEmpty)
            }
        }
        .padding(16)
    }
}

private struct NewShelfSheet: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var description = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("New Shelf").font(.headline)
            TextField("Name (e.g. Work)", text: $name)
            TextField("Description (optional)", text: $description)
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Create") {
                    Task {
                        do {
                            _ = try await appState.client.createShelf(name: name, description: description)
                            await appState.refreshDataOnly()
                            dismiss()
                        } catch {
                            appState.errorMessage = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 360)
    }
}

private struct EditShelfSheet: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    let shelf: ShelfRecord
    @State private var name = ""
    @State private var description = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Edit Shelf").font(.headline)
            Text(shelf.pointer)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
            TextField("Name", text: $name)
            TextField("Description (optional)", text: $description)
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Save") {
                    Task {
                        do {
                            _ = try await appState.client.updateShelf(
                                pointer: shelf.pointer,
                                name: name,
                                description: description
                            )
                            await appState.refreshDataOnly()
                            dismiss()
                        } catch {
                            appState.errorMessage = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 360)
        .onAppear {
            name = shelf.name
            description = shelf.description
        }
    }
}

private struct NewPageSheet: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    @State var defaultShelf: String
    @State private var title = ""
    @State private var bodyText = ""
    @State private var tagsText = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("New Page").font(.headline)
            Picker("Shelf", selection: $defaultShelf) {
                ForEach(appState.shelves) { s in Text(s.name).tag(s.slug) }
            }
            TextField("Title", text: $title)
            TextField("Tags (comma separated)", text: $tagsText)
            TextEditor(text: $bodyText)
                .font(.body.monospaced())
                .frame(height: 150)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.25)))
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Save") {
                    let tags = tagsText.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
                    Task {
                        do {
                            _ = try await appState.client.createPage(
                                shelf: defaultShelf,
                                title: title,
                                body: bodyText,
                                tags: tags
                            )
                            await appState.refreshDataOnly()
                            dismiss()
                        } catch {
                            appState.errorMessage = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(title.trimmingCharacters(in: .whitespaces).isEmpty || defaultShelf.isEmpty)
            }
        }
        .padding(20)
        .frame(width: 440)
    }
}

private struct NewBookSheet: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    @State var defaultShelf: String
    @State private var title = ""
    @State private var description = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("New Book").font(.headline)
            Picker("Shelf", selection: $defaultShelf) {
                ForEach(appState.shelves) { s in Text(s.name).tag(s.slug) }
            }
            TextField("Title", text: $title)
            TextField("Description (optional)", text: $description)
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Create") {
                    Task {
                        do {
                            _ = try await appState.client.createBook(
                                shelf: defaultShelf,
                                title: title,
                                description: description
                            )
                            await appState.refreshDataOnly()
                            dismiss()
                        } catch {
                            appState.errorMessage = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(title.trimmingCharacters(in: .whitespaces).isEmpty || defaultShelf.isEmpty)
            }
        }
        .padding(20)
        .frame(width: 380)
    }
}
