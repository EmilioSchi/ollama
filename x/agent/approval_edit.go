package agent

import (
	"fmt"
	"path/filepath"
	"strings"
)

func editToolDisplayName(toolName string) (string, bool) {
	if toolName == "edit" {
		return "Edit", true
	}
	return "", false
}

func editAllowlistKey(args map[string]any) (string, bool) {
	filePath, ok := editFilePathArg(args)
	if !ok {
		return "", false
	}

	resolved, err := resolveEditApprovalPath(filePath)
	if err != nil {
		return "", false
	}

	return "edit:" + resolved, true
}

func BuildEditApprovalOptions(args map[string]any) ApprovalPromptOptions {
	filePath, ok := editFilePathArg(args)
	if !ok {
		return ApprovalPromptOptions{}
	}

	options := ApprovalPromptOptions{
		AllowlistInfo: fmt.Sprintf("edits to %s", filePath),
	}
	if editPathOutsideCwd(filePath) {
		options.Warnings = []string{"edit modifies a file outside the current directory"}
	}
	return options
}

func formatEditToolDisplay(args map[string]any) (string, bool) {
	filePath, ok := editFilePathArg(args)
	if !ok {
		return "", false
	}

	var sb strings.Builder
	sb.WriteString("Tool: Edit\n")
	sb.WriteString(fmt.Sprintf("File: %s", filePath))

	if oldString, ok := editStringArg(args, "oldString", "old_string"); ok {
		sb.WriteString(fmt.Sprintf("\nOld: %s", truncateDisplayText(oldString, 120)))
	}
	if newString, ok := editStringArg(args, "newString", "new_string"); ok {
		sb.WriteString(fmt.Sprintf("\nNew: %s", truncateDisplayText(newString, 120)))
	}
	if replaceAll, ok := args["replaceAll"].(bool); ok && replaceAll {
		sb.WriteString("\nReplace all: true")
	}

	return sb.String(), true
}

func formatEditApprovalResult(label string, args map[string]any) (string, bool) {
	filePath, ok := editFilePathArg(args)
	if !ok {
		return "", false
	}
	return fmt.Sprintf("\033[1m%s:\033[0m Edit: %s", label, truncateDisplayText(filePath, 60)), true
}

func editFilePathArg(args map[string]any) (string, bool) {
	return editStringArg(args, "filePath", "file_path")
}

func editStringArg(args map[string]any, names ...string) (string, bool) {
	for _, name := range names {
		if value, ok := args[name].(string); ok && value != "" {
			return value, true
		}
	}
	return "", false
}

func resolveEditApprovalPath(filePath string) (string, error) {
	if !filepath.IsAbs(filePath) {
		cwd, err := filepath.Abs(".")
		if err != nil {
			return "", err
		}
		filePath = filepath.Join(cwd, filePath)
	}
	return filepath.Abs(filePath)
}

func editPathOutsideCwd(filePath string) bool {
	resolved, err := resolveEditApprovalPath(filePath)
	if err != nil {
		return false
	}

	cwd, err := filepath.Abs(".")
	if err != nil {
		return false
	}

	rel, err := filepath.Rel(cwd, resolved)
	if err != nil {
		return false
	}

	return rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel)
}
