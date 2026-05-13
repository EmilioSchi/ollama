package tools

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"

	"github.com/ollama/ollama/api"
	"github.com/pmezard/go-difflib/difflib"
)

const (
	singleCandidateSimilarityThreshold    = 0.0
	multipleCandidatesSimilarityThreshold = 0.3
)

var (
	editLocksMu sync.Mutex
	editLocks   = map[string]*sync.Mutex{}
	utf8BOM     = []byte{0xef, 0xbb, 0xbf}
)

// EditTool modifies files by replacing an exact or near-exact string.
type EditTool struct{}

// Name returns the tool name.
func (e *EditTool) Name() string {
	return "edit"
}

// Description returns a description of the tool.
func (e *EditTool) Description() string {
	return "Edit a file by replacing oldString with newString. Use oldString as an exact snippet from the file; include enough surrounding context to make the match unique. Set replaceAll to true to replace every occurrence. Use an empty oldString to create or overwrite a file."
}

// Schema returns the tool's parameter schema.
func (e *EditTool) Schema() api.ToolFunction {
	props := api.NewToolPropertiesMap()
	props.Set("filePath", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: "The absolute or workspace-relative path to the file to modify",
	})
	props.Set("oldString", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: "The text to replace. Must match exactly unless a fallback matcher can identify a unique intended block. Use an empty string to create or overwrite the file.",
	})
	props.Set("newString", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: "The text to replace oldString with. Must be different from oldString.",
	})
	props.Set("replaceAll", api.ToolProperty{
		Type:        api.PropertyType{"boolean"},
		Description: "Replace all occurrences of oldString. Defaults to false.",
	})

	return api.ToolFunction{
		Name:        e.Name(),
		Description: e.Description(),
		Parameters: api.ToolFunctionParameters{
			Type:       "object",
			Properties: props,
			Required:   []string{"filePath", "oldString", "newString"},
		},
	}
}

// Execute applies the edit and returns a unified diff.
func (e *EditTool) Execute(args map[string]any) (string, error) {
	filePath, ok := stringArg(args, "filePath", "file_path")
	if !ok || filePath == "" {
		return "", fmt.Errorf("filePath parameter is required")
	}

	oldString, ok := stringArg(args, "oldString", "old_string")
	if !ok {
		return "", fmt.Errorf("oldString parameter is required")
	}

	newString, ok := stringArg(args, "newString", "new_string")
	if !ok {
		return "", fmt.Errorf("newString parameter is required")
	}

	if oldString == newString {
		return "", fmt.Errorf("no changes to apply: oldString and newString are identical")
	}

	replaceAll, _ := boolArg(args, "replaceAll", "replace_all")

	resolvedPath, err := resolveEditPath(filePath)
	if err != nil {
		return "", err
	}

	lock := editLock(resolvedPath)
	lock.Lock()
	defer lock.Unlock()

	contentOld, contentNew, err := e.apply(resolvedPath, oldString, newString, replaceAll)
	if err != nil {
		return "", err
	}

	diff, err := unifiedEditDiff(resolvedPath, contentOld, contentNew)
	if err != nil {
		return "", err
	}

	additions, deletions := countPatchChanges(diff)
	if diff == "" {
		return "Edit applied successfully. No textual diff was produced.", nil
	}

	return fmt.Sprintf("Edit applied successfully.\n\n%s\n%d additions, %d deletions", diff, additions, deletions), nil
}

func (e *EditTool) apply(filePath string, oldString string, newString string, replaceAll bool) (string, string, error) {
	if oldString == "" {
		source, mode, err := readEditSource(filePath)
		if err != nil && !os.IsNotExist(err) {
			return "", "", err
		}

		nextText, nextBOM := splitBOM([]byte(newString))
		desiredBOM := source.bom || nextBOM
		if err := writeEditFile(filePath, joinBOM(nextText, desiredBOM), mode); err != nil {
			return "", "", err
		}

		return source.text, nextText, nil
	}

	source, mode, err := readEditSource(filePath)
	if err != nil {
		if os.IsNotExist(err) {
			return "", "", fmt.Errorf("file %s not found", filePath)
		}
		return "", "", err
	}

	ending := detectLineEnding(source.text)
	old := convertToLineEnding(normalizeLineEndings(oldString), ending)
	replacement := convertToLineEnding(normalizeLineEndings(newString), ending)

	replaced, err := replaceEdit(source.text, old, replacement, replaceAll)
	if err != nil {
		return "", "", err
	}

	nextText, nextBOM := splitBOM([]byte(replaced))
	desiredBOM := source.bom || nextBOM
	if err := writeEditFile(filePath, joinBOM(nextText, desiredBOM), mode); err != nil {
		return "", "", err
	}

	return source.text, nextText, nil
}

func stringArg(args map[string]any, names ...string) (string, bool) {
	for _, name := range names {
		if value, ok := args[name].(string); ok {
			return value, true
		}
	}
	return "", false
}

func boolArg(args map[string]any, names ...string) (bool, bool) {
	for _, name := range names {
		if value, ok := args[name].(bool); ok {
			return value, true
		}
	}
	return false, false
}

func resolveEditPath(filePath string) (string, error) {
	if filePath == "" {
		return "", fmt.Errorf("filePath parameter is required")
	}
	if !filepath.IsAbs(filePath) {
		cwd, err := os.Getwd()
		if err != nil {
			return "", fmt.Errorf("getting current directory: %w", err)
		}
		filePath = filepath.Join(cwd, filePath)
	}
	return filepath.Abs(filePath)
}

func editLock(filePath string) *sync.Mutex {
	editLocksMu.Lock()
	defer editLocksMu.Unlock()

	if lock, ok := editLocks[filePath]; ok {
		return lock
	}

	lock := &sync.Mutex{}
	editLocks[filePath] = lock
	return lock
}

type editSource struct {
	text string
	bom  bool
}

func readEditSource(filePath string) (editSource, os.FileMode, error) {
	info, err := os.Stat(filePath)
	if err != nil {
		return editSource{}, 0o644, err
	}
	if info.IsDir() {
		return editSource{}, 0o644, fmt.Errorf("path is a directory, not a file: %s", filePath)
	}

	data, err := os.ReadFile(filePath)
	if err != nil {
		return editSource{}, info.Mode(), err
	}

	text, bom := splitBOM(data)
	return editSource{text: text, bom: bom}, info.Mode(), nil
}

func splitBOM(data []byte) (string, bool) {
	if bytes.HasPrefix(data, utf8BOM) {
		return string(data[len(utf8BOM):]), true
	}
	return string(data), false
}

func joinBOM(text string, bom bool) []byte {
	if !bom {
		return []byte(text)
	}

	data := make([]byte, 0, len(utf8BOM)+len(text))
	data = append(data, utf8BOM...)
	data = append(data, text...)
	return data
}

func writeEditFile(filePath string, data []byte, mode os.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(filePath), 0o755); err != nil {
		return fmt.Errorf("creating parent directories: %w", err)
	}
	if mode == 0 {
		mode = 0o644
	}
	return os.WriteFile(filePath, data, mode)
}

func normalizeLineEndings(text string) string {
	return strings.ReplaceAll(text, "\r\n", "\n")
}

func detectLineEnding(text string) string {
	if strings.Contains(text, "\r\n") {
		return "\r\n"
	}
	return "\n"
}

func convertToLineEnding(text string, ending string) string {
	if ending == "\n" {
		return text
	}
	return strings.ReplaceAll(text, "\n", "\r\n")
}

type editReplacer func(content string, find string) []string

func simpleReplacer(_ string, find string) []string {
	return []string{find}
}

func lineTrimmedReplacer(content string, find string) []string {
	originalLines := strings.Split(content, "\n")
	searchLines := strings.Split(find, "\n")
	searchLines = trimTrailingEmptyLine(searchLines)
	if len(searchLines) == 0 || len(originalLines) < len(searchLines) {
		return nil
	}

	var matches []string
	for i := 0; i <= len(originalLines)-len(searchLines); i++ {
		matched := true
		for j := range searchLines {
			if strings.TrimSpace(originalLines[i+j]) != strings.TrimSpace(searchLines[j]) {
				matched = false
				break
			}
		}
		if matched {
			matches = append(matches, strings.Join(originalLines[i:i+len(searchLines)], "\n"))
		}
	}
	return matches
}

func blockAnchorReplacer(content string, find string) []string {
	originalLines := strings.Split(content, "\n")
	searchLines := trimTrailingEmptyLine(strings.Split(find, "\n"))
	if len(searchLines) < 3 {
		return nil
	}

	firstLineSearch := strings.TrimSpace(searchLines[0])
	lastLineSearch := strings.TrimSpace(searchLines[len(searchLines)-1])

	type candidate struct {
		startLine int
		endLine   int
	}

	var candidates []candidate
	for i := range originalLines {
		if strings.TrimSpace(originalLines[i]) != firstLineSearch {
			continue
		}
		for j := i + 2; j < len(originalLines); j++ {
			if strings.TrimSpace(originalLines[j]) == lastLineSearch {
				candidates = append(candidates, candidate{startLine: i, endLine: j})
				break
			}
		}
	}
	if len(candidates) == 0 {
		return nil
	}

	if len(candidates) == 1 {
		c := candidates[0]
		if blockSimilarity(originalLines, searchLines, c.startLine, c.endLine) >= singleCandidateSimilarityThreshold {
			return []string{strings.Join(originalLines[c.startLine:c.endLine+1], "\n")}
		}
		return nil
	}

	var best *candidate
	maxSimilarity := -1.0
	for i := range candidates {
		c := candidates[i]
		similarity := blockSimilarity(originalLines, searchLines, c.startLine, c.endLine)
		if similarity > maxSimilarity {
			maxSimilarity = similarity
			best = &c
		}
	}

	if best != nil && maxSimilarity >= multipleCandidatesSimilarityThreshold {
		return []string{strings.Join(originalLines[best.startLine:best.endLine+1], "\n")}
	}
	return nil
}

func blockSimilarity(originalLines []string, searchLines []string, startLine int, endLine int) float64 {
	actualBlockSize := endLine - startLine + 1
	linesToCheck := min(len(searchLines)-2, actualBlockSize-2)
	if linesToCheck <= 0 {
		return 1.0
	}

	var similarity float64
	for j := 1; j < len(searchLines)-1 && j < actualBlockSize-1; j++ {
		originalLine := strings.TrimSpace(originalLines[startLine+j])
		searchLine := strings.TrimSpace(searchLines[j])
		maxLen := max(len(originalLine), len(searchLine))
		if maxLen == 0 {
			continue
		}
		similarity += 1 - float64(levenshtein(originalLine, searchLine))/float64(maxLen)
	}

	return similarity / float64(linesToCheck)
}

func whitespaceNormalizedReplacer(content string, find string) []string {
	normalizeWhitespace := func(text string) string {
		return strings.Join(strings.Fields(text), " ")
	}

	normalizedFind := normalizeWhitespace(find)
	lines := strings.Split(content, "\n")

	var matches []string
	for _, line := range lines {
		normalizedLine := normalizeWhitespace(line)
		switch {
		case normalizedLine == normalizedFind:
			matches = append(matches, line)
		case strings.Contains(normalizedLine, normalizedFind):
			words := strings.Fields(strings.TrimSpace(find))
			if len(words) == 0 {
				continue
			}
			parts := make([]string, 0, len(words))
			for _, word := range words {
				parts = append(parts, regexp.QuoteMeta(word))
			}
			re, err := regexp.Compile(strings.Join(parts, `\s+`))
			if err != nil {
				continue
			}
			if match := re.FindString(line); match != "" {
				matches = append(matches, match)
			}
		}
	}

	findLines := strings.Split(find, "\n")
	if len(findLines) > 1 {
		for i := 0; i <= len(lines)-len(findLines); i++ {
			block := strings.Join(lines[i:i+len(findLines)], "\n")
			if normalizeWhitespace(block) == normalizedFind {
				matches = append(matches, block)
			}
		}
	}

	return matches
}

func indentationFlexibleReplacer(content string, find string) []string {
	normalizedFind := removeIndentation(find)
	contentLines := strings.Split(content, "\n")
	findLines := strings.Split(find, "\n")
	if len(contentLines) < len(findLines) {
		return nil
	}

	var matches []string
	for i := 0; i <= len(contentLines)-len(findLines); i++ {
		block := strings.Join(contentLines[i:i+len(findLines)], "\n")
		if removeIndentation(block) == normalizedFind {
			matches = append(matches, block)
		}
	}
	return matches
}

func removeIndentation(text string) string {
	lines := strings.Split(text, "\n")
	minIndent := -1
	for _, line := range lines {
		if strings.TrimSpace(line) == "" {
			continue
		}
		indent := len(line) - len(strings.TrimLeft(line, " \t"))
		if minIndent == -1 || indent < minIndent {
			minIndent = indent
		}
	}
	if minIndent <= 0 {
		return text
	}

	out := make([]string, len(lines))
	for i, line := range lines {
		if strings.TrimSpace(line) == "" {
			out[i] = line
			continue
		}
		out[i] = line[minIndent:]
	}
	return strings.Join(out, "\n")
}

func escapeNormalizedReplacer(content string, find string) []string {
	unescapedFind := unescapeEditString(find)
	var matches []string
	if strings.Contains(content, unescapedFind) {
		matches = append(matches, unescapedFind)
	}

	lines := strings.Split(content, "\n")
	findLines := strings.Split(unescapedFind, "\n")
	if len(lines) < len(findLines) {
		return matches
	}

	for i := 0; i <= len(lines)-len(findLines); i++ {
		block := strings.Join(lines[i:i+len(findLines)], "\n")
		if unescapeEditString(block) == unescapedFind {
			matches = append(matches, block)
		}
	}
	return matches
}

func unescapeEditString(value string) string {
	var out strings.Builder
	out.Grow(len(value))

	for i := 0; i < len(value); i++ {
		if value[i] != '\\' || i+1 >= len(value) {
			out.WriteByte(value[i])
			continue
		}

		i++
		switch value[i] {
		case 'n':
			out.WriteByte('\n')
		case 't':
			out.WriteByte('\t')
		case 'r':
			out.WriteByte('\r')
		case '\'', '"', '`', '\\', '$':
			out.WriteByte(value[i])
		case '\n':
			out.WriteByte('\n')
		default:
			out.WriteByte('\\')
			out.WriteByte(value[i])
		}
	}

	return out.String()
}

func trimmedBoundaryReplacer(content string, find string) []string {
	trimmedFind := strings.TrimSpace(find)
	if trimmedFind == find {
		return nil
	}

	var matches []string
	if strings.Contains(content, trimmedFind) {
		matches = append(matches, trimmedFind)
	}

	lines := strings.Split(content, "\n")
	findLines := strings.Split(find, "\n")
	if len(lines) < len(findLines) {
		return matches
	}

	for i := 0; i <= len(lines)-len(findLines); i++ {
		block := strings.Join(lines[i:i+len(findLines)], "\n")
		if strings.TrimSpace(block) == trimmedFind {
			matches = append(matches, block)
		}
	}
	return matches
}

func contextAwareReplacer(content string, find string) []string {
	findLines := trimTrailingEmptyLine(strings.Split(find, "\n"))
	if len(findLines) < 3 {
		return nil
	}

	contentLines := strings.Split(content, "\n")
	firstLine := strings.TrimSpace(findLines[0])
	lastLine := strings.TrimSpace(findLines[len(findLines)-1])

	for i := range contentLines {
		if strings.TrimSpace(contentLines[i]) != firstLine {
			continue
		}

		for j := i + 2; j < len(contentLines); j++ {
			if strings.TrimSpace(contentLines[j]) != lastLine {
				continue
			}

			blockLines := contentLines[i : j+1]
			if len(blockLines) != len(findLines) {
				break
			}

			matchingLines := 0
			totalNonEmptyLines := 0
			for k := 1; k < len(blockLines)-1; k++ {
				blockLine := strings.TrimSpace(blockLines[k])
				findLine := strings.TrimSpace(findLines[k])
				if blockLine != "" || findLine != "" {
					totalNonEmptyLines++
					if blockLine == findLine {
						matchingLines++
					}
				}
			}

			if totalNonEmptyLines == 0 || float64(matchingLines)/float64(totalNonEmptyLines) >= 0.5 {
				return []string{strings.Join(blockLines, "\n")}
			}
			break
		}
	}

	return nil
}

func multiOccurrenceReplacer(content string, find string) []string {
	var matches []string
	startIndex := 0
	for {
		index := strings.Index(content[startIndex:], find)
		if index == -1 {
			break
		}
		matches = append(matches, find)
		startIndex += index + len(find)
	}
	return matches
}

func trimTrailingEmptyLine(lines []string) []string {
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		return lines[:len(lines)-1]
	}
	return lines
}

func replaceEdit(content string, oldString string, newString string, replaceAll bool) (string, error) {
	if oldString == newString {
		return "", fmt.Errorf("no changes to apply: oldString and newString are identical")
	}

	replacers := []editReplacer{
		simpleReplacer,
		lineTrimmedReplacer,
		blockAnchorReplacer,
		whitespaceNormalizedReplacer,
		indentationFlexibleReplacer,
		escapeNormalizedReplacer,
		trimmedBoundaryReplacer,
		contextAwareReplacer,
		multiOccurrenceReplacer,
	}

	notFound := true
	for _, replacer := range replacers {
		for _, search := range replacer(content, oldString) {
			if search == "" {
				continue
			}

			index := strings.Index(content, search)
			if index == -1 {
				continue
			}

			notFound = false
			if replaceAll {
				return strings.ReplaceAll(content, search, newString), nil
			}

			if index != strings.LastIndex(content, search) {
				continue
			}

			return content[:index] + newString + content[index+len(search):], nil
		}
	}

	if notFound {
		return "", fmt.Errorf("could not find oldString in the file. It must match exactly, including whitespace, indentation, and line endings")
	}
	return "", fmt.Errorf("found multiple matches for oldString. Provide more surrounding context to make the match unique")
}

func levenshtein(a string, b string) int {
	if a == "" || b == "" {
		return max(len(a), len(b))
	}

	prev := make([]int, len(b)+1)
	for j := range prev {
		prev[j] = j
	}

	for i := 1; i <= len(a); i++ {
		current := make([]int, len(b)+1)
		current[0] = i
		for j := 1; j <= len(b); j++ {
			cost := 0
			if a[i-1] != b[j-1] {
				cost = 1
			}
			current[j] = min(prev[j]+1, current[j-1]+1, prev[j-1]+cost)
		}
		prev = current
	}

	return prev[len(b)]
}

func unifiedEditDiff(filePath string, oldContent string, newContent string) (string, error) {
	diff, err := difflib.GetUnifiedDiffString(difflib.UnifiedDiff{
		A:        splitDiffLines(normalizeLineEndings(oldContent)),
		B:        splitDiffLines(normalizeLineEndings(newContent)),
		FromFile: filePath,
		ToFile:   filePath,
		Context:  3,
	})
	if err != nil {
		return "", err
	}

	return trimEditDiff(diff), nil
}

func splitDiffLines(text string) []string {
	if text == "" {
		return nil
	}

	lines := strings.SplitAfter(text, "\n")
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	return lines
}

func trimEditDiff(diff string) string {
	lines := strings.Split(diff, "\n")

	minIndent := -1
	for _, line := range lines {
		if len(line) == 0 {
			continue
		}
		prefix := line[0]
		if prefix != '+' && prefix != '-' && prefix != ' ' {
			continue
		}
		if strings.HasPrefix(line, "---") || strings.HasPrefix(line, "+++") {
			continue
		}

		content := line[1:]
		if strings.TrimSpace(content) == "" {
			continue
		}

		indent := len(content) - len(strings.TrimLeft(content, " \t"))
		if minIndent == -1 || indent < minIndent {
			minIndent = indent
		}
	}

	if minIndent <= 0 {
		return diff
	}

	for i, line := range lines {
		if len(line) == 0 {
			continue
		}
		prefix := line[0]
		if prefix != '+' && prefix != '-' && prefix != ' ' {
			continue
		}
		if strings.HasPrefix(line, "---") || strings.HasPrefix(line, "+++") {
			continue
		}

		content := line[1:]
		if len(content) >= minIndent {
			lines[i] = line[:1] + content[minIndent:]
		}
	}

	return strings.Join(lines, "\n")
}

func countPatchChanges(diff string) (int, int) {
	additions := 0
	deletions := 0
	for _, line := range strings.Split(diff, "\n") {
		switch {
		case strings.HasPrefix(line, "+++") || strings.HasPrefix(line, "---"):
			continue
		case strings.HasPrefix(line, "+"):
			additions++
		case strings.HasPrefix(line, "-"):
			deletions++
		}
	}
	return additions, deletions
}
