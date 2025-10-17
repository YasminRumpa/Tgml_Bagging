install.packages(c("glmnet", "randomForest", "e1071", "data.table", "doParallel", "nnet", "pROC"),
                 repos = "http://cran.us.r-project.org", dependencies = TRUE)
library(glmnet)
library(randomForest)
library(e1071)
library(data.table)
library(doParallel)
library(nnet)
library(pROC)


generate_data <- function(scenario, n = 1000, p = 10, q = 10, seed = 1, binary = FALSE) {
  set.seed(seed)
  X <- matrix(rnorm(n * p), ncol = p)
  Z <- matrix(rnorm(n * q), ncol = q)
  colnames(X) <- paste0("X", 1:p)
  colnames(Z) <- paste0("Z", 1:q)
  tau <- rep(NA, n)
  tau[X[,1] < 0 & X[,2] < 0] <- 1
  tau[X[,1] >= 0 & X[,2] < 0] <- 2
  tau[X[,1] < 0 & X[,2] >= 0] <- 3
  tau[X[,1] >= 0 & X[,2] >= 0] <- 4
  Z1 <- Z2 <- rep(NA, n)
  Z1[tau == 1] <- Z[tau == 1, 1]; Z2[tau == 1] <- Z[tau == 1, 2]
  Z1[tau == 2] <- Z[tau == 2, 3]; Z2[tau == 2] <- Z[tau == 2, 4]
  Z1[tau == 3] <- Z[tau == 3, 5]; Z2[tau == 3] <- Z[tau == 3, 6]
  Z1[tau == 4] <- Z[tau == 4, 7]; Z2[tau == 4] <- Z[tau == 4, 8]
  if (!binary) {
    if (scenario == 1) Y <- 2 * Z1 - Z2 + rnorm(n)
    else if (scenario == 2) Y <- 3 * Z1^2 + 2 * sin(Z2) + rnorm(n)
    else if (scenario == 3) Y <- 5 * sin(Z1) + 0.5 * X[,2]^3 - 2 * Z1 * Z2 + rnorm(n)
  } else {
    if (scenario == 4) prob <- plogis(2 * Z1 - Z2)
    else if (scenario == 5) prob <- plogis(3 * Z1^2 + 2 * sin(Z2))
    else if (scenario == 6) prob <- plogis(5 * sin(Z1) + 0.5 * X[,2]^3 - 2 * Z1 * Z2)
    Y <- rbinom(n, 1, prob)
  }
  list(y = Y, x = X, z = Z)
}


baseline_models <- function(y_train, z_train, y_test, z_test) {
  is_binary <- length(unique(y_train)) == 2
  df_train <- data.frame(z_train); colnames(df_train) <- paste0("V", 1:ncol(z_train))
  df_test  <- data.frame(z_test);  colnames(df_test)  <- paste0("V", 1:ncol(z_test))
  
  
  fit_lm <- if (is_binary) glm(y_train ~ ., data = df_train, family = binomial)
  else lm(y_train ~ ., data = df_train)
  pred_lm <- predict(fit_lm, newdata = df_test, type = "response")
  met_lm <- if (is_binary) auc(y_test, pred_lm)@auc else mean((y_test - pred_lm)^2)
  
  
  fit_lasso <- cv.glmnet(as.matrix(z_train), y_train, family = if (is_binary) "binomial" else "gaussian")
  pred_lasso <- predict(fit_lasso, newx = as.matrix(z_test), s = "lambda.min", type = if (is_binary) "response" else "link")
  met_lasso <- if (is_binary) auc(y_test, pred_lasso)@auc else mean((y_test - pred_lasso)^2)
  
  
  fit_rf <- randomForest(x = z_train, y = y_train, strata = if (is_binary) y_train else NULL)
  pred_rf <- predict(fit_rf, z_test, type = if (is_binary) "prob" else "response")
  pred_rf <- if (is_binary) pred_rf[,2] else pred_rf
  met_rf <- if (is_binary) auc(y_test, pred_rf)@auc else mean((y_test - pred_rf)^2)
  
  
  fit_svm <- svm(x = z_train, y = y_train, type = if (is_binary) "C-classification" else "eps-regression", probability = is_binary)
  pred_svm <- predict(fit_svm, z_test, probability = is_binary)
  pred_svm <- if (is_binary) attr(pred_svm, "probabilities")[,2] else pred_svm
  met_svm <- if (is_binary) auc(y_test, pred_svm)@auc else mean((y_test - pred_svm)^2)
  
  
  fit_nn <- nnet(y_train ~ ., data = df_train, size = 10, linout = !is_binary, entropy = is_binary, maxit = 200)
  pred_nn <- predict(fit_nn, newdata = df_test, type = "raw")
  met_nn <- if (is_binary) auc(y_test, pred_nn)@auc else mean((y_test - pred_nn)^2)
  
  c(Linear = met_lm, Lasso = met_lasso, RandomForest = met_rf, SVM = met_svm, NN = met_nn)
}


model_list <- list(
  linear = list(
    fit = function(y, z, is_binary = FALSE) {
      df <- data.frame(z); colnames(df) <- paste0("V", 1:ncol(z))
      if (is_binary) glm(y ~ ., data = df, family = binomial)
      else lm(y ~ ., data = df)
    },
    pred = function(fit, z, prob = FALSE) {
      df <- data.frame(z); colnames(df) <- paste0("V", 1:ncol(z))
      predict(fit, newdata = df, type = if (prob) "response" else "vector")
    }
  ),
  lasso = list(
    fit = function(y, z, is_binary = FALSE) {
      cv.glmnet(as.matrix(z), y, family = if (is_binary) "binomial" else "gaussian")
    },
    pred = function(fit, z, prob = FALSE) {
      as.numeric(predict(fit, newx = as.matrix(z), s = "lambda.min", type = if (prob) "response" else "link"))
    }
  ),
  rf = list(
    fit = function(y, z, is_binary = FALSE) {
      randomForest(x = z, y = y, strata = if (is_binary) y else NULL)
    },
    pred = function(fit, z, prob = FALSE) {
      preds <- predict(fit, z, type = if (prob) "prob" else "response")
      if (prob) preds[,2] else preds
    }
  ),
  svm = list(
    fit = function(y, z, is_binary = FALSE) {
      svm(x = z, y = y, type = if (is_binary) "C-classification" else "eps-regression", probability = is_binary)
    },
    pred = function(fit, z, prob = FALSE) {
      preds <- predict(fit, z, probability = prob)
      if (prob) attr(preds, "probabilities")[,2] else preds
    }
  ),
  nn = list(
    fit = function(y, z, is_binary = FALSE) {
      df <- data.frame(z); colnames(df) <- paste0("V", 1:ncol(z))
      nnet(y ~ ., data = df, size = 10, linout = !is_binary, entropy = is_binary, maxit = 200)
    },
    pred = function(fit, z, prob = FALSE) {
      df <- data.frame(z); colnames(df) <- paste0("V", 1:ncol(z))
      predict(fit, newdata = df, type = if (prob) "raw" else "vector")
    }
  )
)


best_model <- function(y1, z1, y2, z2, is_binary = FALSE) {
  ml_list <- list()
  
  
  z1 <- as.data.frame(z1)
  z2 <- as.data.frame(z2)
  
  
  fit_lm <- lm(y1 ~ ., data = z1)
  ml_list$LM <- list(
    fit = fit_lm,
    pred = function(fit, z, prob = FALSE) {
      z <- as.data.frame(z)
      predict(fit, newdata = z)
    }
  )
  
  
  x_mat <- as.matrix(z1)
  y_vec <- as.numeric(y1)
  fit_lasso <- cv.glmnet(x_mat, y_vec, alpha = 1, family = ifelse(is_binary, "binomial", "gaussian"))
  ml_list$Lasso <- list(
    fit = fit_lasso,
    pred = function(fit, z, prob = FALSE) {
      z_mat <- as.matrix(z)
      if (is_binary) {
        predict(fit, newx = z_mat, s = "lambda.min", type = "response")
      } else {
        predict(fit, newx = z_mat, s = "lambda.min")
      }
    }
  )
  
  
  fit_rf <- randomForest(x = z1, y = y1)
  ml_list$RF <- list(
    fit = fit_rf,
    pred = function(fit, z, prob = FALSE) {
      z <- as.data.frame(z)
      predict(fit, newdata = z)
    }
  )
  
  
  fit_svm <- svm(x = z1, y = y1, probability = is_binary)
  ml_list$SVM <- list(
    fit = fit_svm,
    pred = function(fit, z, prob = FALSE) {
      z <- as.data.frame(z)
      predict(fit, newdata = z, probability = prob)
    }
  )
  
  
  fit_nn <- nnet(x = as.matrix(z1), y = as.numeric(y1), size = min(5, ncol(z1)), linout = !is_binary, trace = FALSE, maxit = 200)
  ml_list$NN <- list(
    fit = fit_nn,
    pred = function(fit, z, prob = FALSE) {
      as.numeric(predict(fit, as.matrix(z), type = "raw"))
    }
  )
  
  
  ml_list$Mean <- list(
    fit = mean(y1),
    pred = function(fit, z, prob = FALSE) {
      if (is.null(nrow(z))) rep(fit, length(z)) else rep(fit, nrow(z))
    }
  )
  
  
  errors <- sapply(ml_list, function(ml_lt) {
    preds <- ml_lt$pred(ml_lt$fit, z2, prob = is_binary)
    if (is_binary) {
      auc <- tryCatch({
        if (!requireNamespace("pROC", quietly = TRUE)) install.packages("pROC")
        library(pROC)
        auc(y2, as.numeric(preds))
      }, error = function(e) 0.5)
      return(1 - auc) 
    } else {
      return(mean((y2 - preds)^2)) 
    }
  })
  
  best_name <- names(errors)[which.min(errors)]
  return(ml_list[[best_name]])
}



predict_tree <- function(x, z, tree_res, prob = FALSE) {
  x_sel <- tree_res$x_sel
  cut_sel <- tree_res$cut_sel
  ml_sel <- tree_res$ml_sel
  internal_node <- tree_res$internal_node
  terminal_node <- tree_res$terminal_node
  
  n <- nrow(x)
  y_pred <- rep(NA, n)
  if (is.null(internal_node) || length(internal_node) == 0) {
    y_pred <- ml_sel[[1]]$pred(ml_sel[[1]]$fit, z, prob = prob)
  } else {
    node_hat <- rep(1, n)
    for (s in internal_node) {
      idx_s <- which(node_hat == s)
      if (length(idx_s) == 0) next
      x_s <- x[idx_s, x_sel[s], drop = TRUE]
      cut_s <- cut_sel[s]
      lt_s <- idx_s[which(x_s <= cut_s)]
      rt_s <- setdiff(idx_s, lt_s)
      node_hat[lt_s] <- 2 * s
      node_hat[rt_s] <- 2 * s + 1
    }
    for (s in terminal_node) {
      idx_s <- which(node_hat == s)
      if (length(idx_s) > 0) {
        z_s <- z[idx_s,,drop=FALSE]
        y_pred[idx_s] <- ml_sel[[s]]$pred(ml_sel[[s]]$fit, z_s, prob = prob)
      }
    }
  }
  return(as.numeric(y_pred))
}


build_tree <- function(y1, x1, z1, p1, q_cut1, q_cut1_max, cut1,
                       node, terminal_node, internal_node, mse, ml_sel, x_sel, cut_sel, min_samples,
                       y2, x2, z2, max_depth = Inf, current_depth = 1, is_binary = FALSE) {
  if (current_depth >= max_depth) {
    return(list(mse = mse, x_sel = x_sel, cut_sel = cut_sel, ml_sel = ml_sel,
                internal_node = internal_node, terminal_node = terminal_node))
  }
  mse_comb <- matrix(NA, p1, q_cut1_max)
  for (j in 1:p1) {
    for (k in 1:q_cut1[j]) {
      cut1_jk <- cut1[[j]][k]
      lt1 <- which(x1[,j] <= cut1_jk)
      rt1 <- setdiff(1:nrow(x1), lt1)
      lt2 <- which(x2[,j] <= cut1_jk)
      rt2 <- setdiff(1:nrow(x2), lt2)
      n1_lt <- length(lt1)
      n1_rt <- length(rt1)
      n2_lt <- length(lt2)
      n2_rt <- length(rt2)
      cond1 <- min(n1_lt, n1_rt) > min_samples
      cond2 <- min(n2_lt, n2_rt) > 0
      if (cond1 & cond2) {
        y1_lt <- y1[lt1]; z1_lt <- z1[lt1,,drop=FALSE]
        y1_rt <- y1[rt1]; z1_rt <- z1[rt1,,drop=FALSE]
        y2_lt <- y2[lt2]; z2_lt <- z2[lt2,,drop=FALSE]
        y2_rt <- y2[rt2]; z2_rt <- z2[rt2,,drop=FALSE]
        ml_lt <- best_model(y1_lt, z1_lt, y2_lt, z2_lt, is_binary = is_binary)
        ml_rt <- best_model(y1_rt, z1_rt, y2_rt, z2_rt, is_binary = is_binary)
        y2_lt_pred <- ml_lt$pred(ml_lt$fit, z2, prob = is_binary)
        y2_rt_pred <- ml_rt$pred(ml_rt$fit, z2, prob = is_binary)
        y2_pred <- ifelse(x2[,j] <= cut1_jk, y2_lt_pred, y2_rt_pred)
        mse_comb[j,k] <- if (is_binary) -auc(y2, y2_pred)@auc else mean((y2 - y2_pred)^2)
      }
    }
  }
  mse_comb[is.na(mse_comb)] <- Inf
  mse_min <- min(mse_comb)
  if (is.infinite(mse_min)) {
    return(list(mse = mse, x_sel = x_sel, cut_sel = cut_sel, ml_sel = ml_sel,
                internal_node = internal_node, terminal_node = terminal_node))
  } else {
    mse_comb_which <- which(mse_comb == mse_min, arr.ind = TRUE)
    if (nrow(mse_comb_which) > 1)
      mse_comb_which <- mse_comb_which[sample(1:nrow(mse_comb_which), 1),]
    x_sel[node] <- mse_comb_which[1]
    cut_sel[node] <- cut1[[x_sel[node]]][mse_comb_which[2]]
    lt1 <- which(x1[,x_sel[node]] <= cut_sel[node])
    rt1 <- setdiff(1:nrow(x1), lt1)
    lt2 <- which(x2[,x_sel[node]] <= cut_sel[node])
    rt2 <- setdiff(1:nrow(x2), lt2)
    y1_lt <- y1[lt1]; x1_lt <- x1[lt1,,drop=FALSE]; z1_lt <- z1[lt1,,drop=FALSE]
    y1_rt <- y1[rt1]; x1_rt <- x1[rt1,,drop=FALSE]; z1_rt <- z1[rt1,,drop=FALSE]
    y2_lt <- y2[lt2]; x2_lt <- x2[lt2,,drop=FALSE]; z2_lt <- z2[lt2,,drop=FALSE]
    y2_rt <- y2[rt2]; x2_rt <- x2[rt2,,drop=FALSE]; z2_rt <- z2[rt2,,drop=FALSE]
    node_lt <- 2 * node
    node_rt <- 2 * node + 1
    ml_sel[[node_lt]] <- best_model(y1_lt, z1_lt, y2_lt, z2_lt, is_binary = is_binary)
    ml_sel[[node_rt]] <- best_model(y1_rt, z1_rt, y2_rt, z2_rt, is_binary = is_binary)
    internal_node <- c(internal_node, node)
    terminal_node <- setdiff(c(terminal_node, node_lt, node_rt), node)
    
    left_res <- build_tree(y1 = y1_lt, x1 = x1_lt, z1 = z1_lt, p1 = p1, q_cut1 = q_cut1, q_cut1_max = q_cut1_max, cut1 = cut1,
                           node = node_lt, terminal_node = terminal_node, internal_node = internal_node, mse = mse_min,
                           ml_sel = ml_sel, x_sel = x_sel, cut_sel = cut_sel, min_samples = min_samples,
                           y2 = y2_lt, x2 = x2_lt, z2 = z2_lt, max_depth = max_depth, current_depth = current_depth + 1, is_binary = is_binary)
    
    mse <- left_res$mse
    x_sel <- left_res$x_sel
    cut_sel <- left_res$cut_sel
    ml_sel <- left_res$ml_sel
    internal_node <- left_res$internal_node
    terminal_node <- left_res$terminal_node
    
    right_res <- build_tree(y1 = y1_rt, x1 = x1_rt, z1 = z1_rt, p1 = p1, q_cut1 = q_cut1, q_cut1_max = q_cut1_max, cut1 = cut1,
                            node = node_rt, terminal_node = terminal_node, internal_node = internal_node, mse = mse,
                            ml_sel = ml_sel, x_sel = x_sel, cut_sel = cut_sel, min_samples = min_samples,
                            y2 = y2_rt, x2 = x2_rt, z2 = z2_rt, max_depth = max_depth, current_depth = current_depth + 1, is_binary = is_binary)
    
    return(list(mse = right_res$mse, x_sel = right_res$x_sel, cut_sel = right_res$cut_sel,
                ml_sel = right_res$ml_sel, internal_node = right_res$internal_node, terminal_node = right_res$terminal_node))
  }
}


tgml_single_tree <- function(y, x, z, idx, min_samples = 50, max_depth = Inf) {
  n <- length(y)
  oob <- setdiff(1:n, unique(idx))
  if (length(oob) == 0) {
    warning("OOB empty for this bootstrap; using 70/30 internal split for validation")
    set.seed(123)
    tr_idx <- sample(idx, size = floor(0.7 * length(idx)))
    val_idx <- setdiff(idx, tr_idx)
  } else {
    tr_idx = idx
    val_idx = oob
  }
  y1 <- y[tr_idx]; x1 <- x[tr_idx,,drop=FALSE]; z1 <- z[tr_idx,,drop=FALSE]
  y2 <- y[val_idx]; x2 <- x[val_idx,,drop=FALSE]; z2 <- z[val_idx,,drop=FALSE]
  is_binary <- length(unique(y1)) == 2
  
  node <- 1
  terminal_node <- 1
  internal_node <- NULL
  ml_sel <- list()
  ml_sel[[node]] <- best_model(y1, z1, y2, z2, is_binary = is_binary)
  mse <- ml_sel[[node]]$metric
  x_sel <- rep(NA, 4 * ncol(x))
  cut_sel <- rep(NA, length(x_sel))
  
  cut1 <- list()
  p1 <- ncol(x)
  for (j in 1:p1) {
    cut1[[j]] <- unique(x1[,j])
    if (length(cut1[[j]]) > 9) cut1[[j]] <- sort(sample(cut1[[j]], 10))
  }
  q_cut1 <- sapply(cut1, length)
  q_cut1_max <- max(q_cut1)
  
  tree_res <- build_tree(y1 = y1, x1 = x1, z1 = z1, p1 = p1, q_cut1 = q_cut1, q_cut1_max = q_cut1_max, cut1 = cut1,
                         node = node, terminal_node = terminal_node, internal_node = internal_node, mse = mse,
                         ml_sel = ml_sel, x_sel = x_sel, cut_sel = cut_sel, min_samples = min_samples,
                         y2 = y2, x2 = x2, z2 = z2, max_depth = max_depth, is_binary = is_binary)
  return(tree_res)
}




tgml_bagging <- function(y, x, z, y_test = NULL, x_test = NULL, z_test = NULL,
                         n_bag = 30, min_samples = 50, seed = 1, parallel = FALSE, n_cores = 2) {
  is_binary <- length(unique(y)) == 2
  set.seed(seed)
  n <- length(y)
  predictions_oob_matrix <- matrix(NA, nrow = n, ncol = n_bag)
  predictions_test_matrix <- NULL
  if (!is.null(y_test) && !is.null(x_test) && !is.null(z_test)) {
    predictions_test_matrix <- matrix(NA, nrow = length(y_test), ncol = n_bag)
  }
  
  if (parallel) {
    cl <- makeCluster(n_cores)
    registerDoParallel(cl)
    foreach_res <- foreach(b = 1:n_bag, .packages = c("glmnet", "randomForest", "e1071", "nnet", "pROC")) %dopar% {
      idx <- sample(1:n, n, replace = TRUE)
      oob <- setdiff(1:n, unique(idx))
      if (length(oob) == 0) return(list(oob_idx = NULL, y_oob_pred = NULL, y_test_pred = NULL))
      tree_res <- tgml_single_tree(y = y, x = x, z = z, idx = idx, min_samples = min_samples, max_depth = Inf)
      y_pred_full <- predict_tree(x, z, tree_res, prob = is_binary)
      y_oob_pred <- rep(NA, n); y_oob_pred[oob] <- y_pred_full[oob]
      y_test_pred <- NULL
      if (!is.null(y_test) && !is.null(x_test) && !is.null(z_test)) {
        y_test_pred <- predict_tree(x_test, z_test, tree_res, prob = is_binary)
      }
      list(oob_idx = oob, y_oob_pred = y_oob_pred, y_test_pred = y_test_pred)
    }
    stopCluster(cl)
    for (b in 1:n_bag) {
      resb <- foreach_res[[b]]
      if (!is.null(resb$y_oob_pred)) predictions_oob_matrix[, b] <- resb$y_oob_pred
      if (!is.null(predictions_test_matrix) && !is.null(resb$y_test_pred)) predictions_test_matrix[, b] <- resb$y_test_pred
    }
  } else {
    for (b in 1:n_bag) {
      message(sprintf("Training TGML base learner %d / %d", b, n_bag))
      idx <- sample(1:n, n, replace = TRUE)
      oob <- setdiff(1:n, unique(idx))
      if (length(oob) == 0) {
        message("OOB empty for this bootstrap - skipping tree")
        next
      }
      tree_res <- tgml_single_tree(y = y, x = x, z = z, idx = idx, min_samples = min_samples, max_depth = Inf)
      y_pred_full <- predict_tree(x, z, tree_res, prob = is_binary)
      y_oob_pred <- rep(NA, n); y_oob_pred[oob] <- y_pred_full[oob]
      predictions_oob_matrix[, b] <- y_oob_pred
      if (!is.null(predictions_test_matrix)) {
        y_test_pred <- predict_tree(x_test, z_test, tree_res, prob = is_binary)
        predictions_test_matrix[, b] <- y_test_pred
      }
    }
  }
  
  y_pred_train <- rep(NA, n)
  for (i in 1:n) {
    preds_i <- predictions_oob_matrix[i, ]
    preds_i <- preds_i[!is.na(preds_i)]
    if (length(preds_i) == 0) {
      preds_all <- predictions_oob_matrix[i, ]
      preds_all <- preds_all[!is.na(preds_all)]
      if (length(preds_all) == 0) y_pred_train[i] <- NA
      else y_pred_train[i] <- mean(preds_all)
    } else {
      y_pred_train[i] <- mean(preds_i)
    }
  }
  
  metric_train <- NA
  if (!all(is.na(y_pred_train))) {
    metric_train <- if (is_binary) auc(y, y_pred_train)@auc else mean((y - y_pred_train)^2, na.rm = TRUE)
  }
  
  metric_test <- NA; y_pred_test <- NULL
  if (!is.null(predictions_test_matrix)) {
    y_pred_test <- apply(predictions_test_matrix, 1, function(x) mean(x, na.rm = TRUE))
    if (all(is.nan(y_pred_test))) {
      y_pred_test <- rep(NA, nrow(predictions_test_matrix))
    }
    metric_test <- if (is_binary) auc(y_test, y_pred_test)@auc else mean((y_test - y_pred_test)^2, na.rm = TRUE)
  }
  
  return(list(y_pred_train = y_pred_train, metric_train = metric_train,
              y_pred_test = y_pred_test, metric_test = metric_test,
              raw_oob_matrix = predictions_oob_matrix,
              raw_test_matrix = predictions_test_matrix))
}



results <- data.table()
n <- 1000
n_bag <- 30
min_samples <- 50
seeds_per_scenario <- 100

for (sc in 1:6) {
  is_binary <- sc > 3
  for (seed in 1:seeds_per_scenario) {
    cat("Scenario", sc, "Seed", seed, "\n")
    data <- generate_data(scenario = sc, n = n, p = 10, q = 10, seed = seed, binary = is_binary)
    n_local <- length(data$y)
    train_idx <- sample(1:n_local, size = floor(0.7 * n_local))
    test_idx <- setdiff(1:n_local, train_idx)
    
    y_train <- data$y[train_idx]
    x_train <- data$x[train_idx, , drop = FALSE]
    z_train <- data$z[train_idx, , drop = FALSE]
    y_test <- data$y[test_idx]
    x_test <- data$x[test_idx, , drop = FALSE]
    z_test <- data$z[test_idx, , drop = FALSE]
    
    xz_train <- cbind(x_train, z_train); xz_test <- cbind(x_test, z_test)
    
    baseline_time <- system.time({
      met_baseline <- baseline_models(y_train, xz_train, y_test, xz_test)
    })
    
    for (model in names(met_baseline)) {
      results <- rbind(results, data.table(
        Scenario = sc,
        Model = model,
        Test_Metric = round(met_baseline[[model]], 4),
        CPU_time = round(baseline_time["elapsed"], 2),
        Metric_Type = if (is_binary) "AUC" else "MSE"
      ))
    }
    
    bag_time <- system.time({
      out_bag <- tgml_bagging(y = y_train, x = x_train, z = z_train,
                              y_test = y_test, x_test = x_test, z_test = z_test,
                              n_bag = n_bag, min_samples = min_samples,
                              seed = seed, parallel = FALSE)
    })
    results <- rbind(results, data.table(
      Scenario = sc,
      Model = "TGML_Bagging",
      Test_Metric = if (!is.null(out_bag$metric_test)) round(out_bag$metric_test, 4) else NA,
      CPU_time = round(bag_time["elapsed"], 2),
      Metric_Type = if (is_binary) "AUC" else "MSE"
    ))
  }
}


summary_results <- results[, .(Avg_Metric = mean(Test_Metric, na.rm = TRUE),
                               SD_Metric = sd(Test_Metric, na.rm = TRUE),
                               Avg_CPU = mean(CPU_time, na.rm = TRUE)),
                           by = .(Scenario, Model, Metric_Type)]
print(summary_results)


