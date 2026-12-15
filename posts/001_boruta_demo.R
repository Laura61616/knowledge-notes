# 001 | Boruta feature selection: reproducible regression example
# Install once: install.packages(c("Boruta", "ranger"))
# Run: Rscript 001_boruta_demo.R
# Or: source("001_boruta_demo.R", chdir = TRUE)
# Existing 001_outputs/001_* results from this example are replaced on rerun.

required <- c("Boruta", "ranger")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  stop("Install missing packages first: install.packages(c(",
       paste(sprintf('"%s"', missing), collapse = ", "), "))")
}

file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_dir <- if (length(file_arg)) {
  dirname(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = TRUE))
} else {
  getwd() # For source(), use chdir = TRUE as shown above.
}
out_dir <- file.path(script_dir, "001_outputs")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
out <- function(name) file.path(out_dir, paste0("001_", name))

# ---- 1. Generate independent observations with known signal ----
set.seed(20261215)
n <- 600L
x1 <- rnorm(n)
x2 <- rnorm(n)
x3 <- rnorm(n)
x4_proxy <- 0.85 * x1 + sqrt(1 - 0.85^2) * rnorm(n)
noise <- as.data.frame(matrix(rnorm(n * 10L), nrow = n))
names(noise) <- sprintf("noise_%02d", seq_len(ncol(noise)))
dat <- data.frame(
  y = 3 * x1 - 2 * x2 + 2 * (x3^2 - 1) + rnorm(n, sd = 1),
  x1 = x1, x2 = x2, x3 = x3, x4_proxy = x4_proxy,
  noise
)

# ---- 2. Split BEFORE supervised feature selection ----
set.seed(20261216)
train_id <- sample.int(n, size = floor(0.7 * n))
train <- dat[train_id, , drop = FALSE]
test <- dat[-train_id, , drop = FALSE]
predictors <- setdiff(names(dat), "y")
stopifnot(!anyNA(dat), nrow(train) + nrow(test) == n)

# ---- 3. Fit Boruta only on the training set ----
# Explicit adapter: ranger scaled permutation importance.
# This avoids relying on a version-dependent Boruta default adapter.
set.seed(20261217)
boruta_fit <- Boruta::Boruta(
  x = train[, predictors, drop = FALSE],
  y = train$y,
  getImp = Boruta::getImpRfZ,
  pValue = 0.01,
  mcAdj = TRUE,
  maxRuns = 200,
  ntree = 500,
  num.threads = 1,
  holdHistory = TRUE,
  doTrace = 1
)
print(boruta_fit)

# ---- 4. Preserve the original three-way decisions ----
stats <- Boruta::attStats(boruta_fit)
stats$feature <- rownames(stats)
stats$simulation_role <- ifelse(
  stats$feature %in% c("x1", "x2", "x3"), "direct_signal",
  ifelse(stats$feature == "x4_proxy", "correlated_proxy", "independent_noise")
)
stats <- stats[order(-stats$medianImp),
               c("feature", "simulation_role", "decision", "meanImp",
                 "medianImp", "minImp", "maxImp", "normHits")]
rownames(stats) <- NULL
selected <- Boruta::getSelectedAttributes(boruta_fit, withTentative = FALSE)
tentative <- names(boruta_fit$finalDecision)[boruta_fit$finalDecision == "Tentative"]

export_data <- data.frame(
  sample_id = seq_len(n),
  split = ifelse(seq_len(n) %in% train_id, "train", "test"),
  dat
)
write.csv(export_data, out("simulated_data.csv"), row.names = FALSE)
write.csv(stats, out("feature_decisions.csv"), row.names = FALSE)
write.csv(data.frame(feature = selected), out("selected_features.csv"), row.names = FALSE)
saveRDS(boruta_fit, out("boruta_fit.rds"))

# Save plots with guaranteed device cleanup, including when plotting fails.
save_png <- function(path, draw, width = 1800, height = 1100) {
  grDevices::png(path, width = width, height = height, res = 170)
  on.exit(grDevices::dev.off(), add = TRUE)
  draw()
}
save_png(out("importance.png"), function() {
  par(mar = c(7, 5, 4, 2) + 0.1)
  plot(boruta_fit, las = 2, cex.axis = 0.8,
       main = "Boruta: real features versus shuffled controls",
       xlab = "", ylab = "Scaled permutation importance")
  legend("topleft",
         legend = c("Confirmed", "Tentative", "Rejected", "Shadow"),
         fill = c("green", "yellow", "red", "blue"),
         bty = "n", cex = 0.8)
})

# ---- 5. Evaluate predefined models on the untouched test set ----
# No tuning or feature decisions are made using these test scores.
# Default mtry changes with the input feature count; this is a workflow demo,
# not a controlled benchmark isolating the effect of feature selection.
fit_rf <- function(features) {
  ranger::ranger(
    x = train[, features, drop = FALSE], y = train$y,
    num.trees = 500, num.threads = 1, seed = 20261218
  )
}
all_model <- fit_rf(predictors)
pred_all <- predict(all_model, data = test[, predictors, drop = FALSE])$predictions
score <- function(label, observed, predicted, feature_count) {
  data.frame(
    model = label, n_features = feature_count,
    RMSE = sqrt(mean((observed - predicted)^2)),
    MAE = mean(abs(observed - predicted)),
    R2 = 1 - sum((observed - predicted)^2) /
      sum((observed - mean(observed))^2)
  )
}
metrics <- score("all_features", test$y, pred_all, length(predictors))
predictions <- data.frame(
  sample_id = export_data$sample_id[export_data$split == "test"],
  observed = test$y, all_features = pred_all
)
selected_model <- NULL
if (length(selected)) {
  selected_model <- fit_rf(selected)
  pred_selected <- predict(selected_model,
                           data = test[, selected, drop = FALSE])$predictions
  predictions$boruta_confirmed <- pred_selected
  metrics <- rbind(metrics, score("boruta_confirmed", test$y, pred_selected,
                                 length(selected)))
} else {
  message("No Confirmed features: selected-feature model skipped; original decisions retained.")
}
write.csv(metrics, out("test_metrics.csv"), row.names = FALSE)
write.csv(predictions, out("test_predictions.csv"), row.names = FALSE)

save_png(out("test_predictions.png"), function() {
  prediction_columns <- setdiff(names(predictions), c("sample_id", "observed"))
  par(mfrow = c(1, length(prediction_columns)), mar = c(5, 5, 4, 1) + 0.1)
  limits <- range(c(predictions$observed,
                    unlist(predictions[prediction_columns], use.names = FALSE)))
  for (column in prediction_columns) {
    plot(predictions$observed, predictions[[column]],
         pch = 19, col = grDevices::adjustcolor("#216E89", alpha.f = 0.65),
         xlim = limits, ylim = limits, asp = 1,
         xlab = "Observed y", ylab = "Predicted y", main = column)
    abline(a = 0, b = 1, col = "#BB4938", lty = 2, lwd = 2)
  }
})

capture.output(sessionInfo(), file = out("sessionInfo.txt"))
write.csv(data.frame(
  package = required,
  version = vapply(required, function(p) as.character(utils::packageVersion(p)), character(1))
), out("package_versions.csv"), row.names = FALSE)
capture.output({
  cat("Boruta example: 001\n")
  cat("Train rows:", nrow(train), " Test rows:", nrow(test), "\n")
  cat("Importance adapter: Boruta::getImpRfZ (ranger)\n")
  cat("Seeds: data=20261215, split=20261216, Boruta=20261217, model=20261218\n")
  cat("Confirmed:", paste(selected, collapse = ", "), "\n")
  cat("Tentative:", if (length(tentative)) paste(tentative, collapse = ", ") else "none", "\n")
  print(boruta_fit)
  print(stats, row.names = FALSE)
  print(metrics, row.names = FALSE)
}, file = out("run_summary.txt"))
print(stats, row.names = FALSE)
print(metrics, row.names = FALSE)
cat("Outputs:", normalizePath(out_dir), "\n")
