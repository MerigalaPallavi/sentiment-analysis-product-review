# Usage: Rscript single_review.R "review text"  -> JSON on stdout
suppressPackageStartupMessages({library(syuzhet);library(jsonlite)})
txt <- commandArgs(trailingOnly=TRUE)[1]
w <- strsplit(trimws(gsub("\\s+"," ", gsub("[^a-z ]"," ", tolower(txt)))), " ")[[1]]
d <- get_sentiment_dictionary("bing"); pos <- unique(w[w %in% d$word[d$value > 0]]); neg <- unique(w[w %in% d$word[d$value < 0]])
s <- get_sentiment(paste(w, collapse=" "), method="bing")
lab <- if (s > 0) "Positive" else if (s < 0) "Negative" else "Neutral"
ex <- sprintf("%d positive and %d negative lexicon word(s) found (Bing lexicon); net score %d => %s.", length(pos), length(neg), as.integer(s), lab)
cat(toJSON(list(sentiment=lab, score=s, positive=pos, negative=neg, explanation=ex), auto_unbox=TRUE))
