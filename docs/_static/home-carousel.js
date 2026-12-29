(function () {
  "use strict";

  function initCarousel() {
    var root = document.querySelector("[data-ft-carousel]");
    if (!root) return;

    var slides = Array.prototype.slice.call(root.querySelectorAll(".panel-slide"));
    var dots = Array.prototype.slice.call(root.querySelectorAll(".panel-dot"));
    var prevBtn = root.querySelector("[data-ft-prev]");
    var nextBtn = root.querySelector("[data-ft-next]");
    var counter = root.querySelector("[data-ft-counter]");
    if (slides.length < 2) return;

    var INTERVAL_MS = 7000;
    var reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var index = 0;
    var timer = null;
    var pausedByHover = false;
    var pausedByFocus = false;
    var isVisible = true;

    function render(nextIndex) {
      index = (nextIndex + slides.length) % slides.length;
      for (var i = 0; i < slides.length; i++) {
        var active = i === index;
        slides[i].classList.toggle("is-active", active);
        slides[i].setAttribute("aria-hidden", active ? "false" : "true");
        var links = slides[i].querySelectorAll("a, button");
        for (var j = 0; j < links.length; j++) {
          links[j].tabIndex = active ? 0 : -1;
        }
      }
      for (var d = 0; d < dots.length; d++) {
        var isCur = d === index;
        dots[d].classList.toggle("is-active", isCur);
        dots[d].setAttribute("aria-selected", isCur ? "true" : "false");
      }
      if (counter) {
        counter.textContent = (index + 1) + " / " + slides.length;
      }
    }

    function stopTimer() {
      if (timer !== null) {
        clearInterval(timer);
        timer = null;
      }
    }

    function startTimer() {
      stopTimer();
      if (reducedMotion || pausedByHover || pausedByFocus || !isVisible || document.hidden) {
        return;
      }
      timer = setInterval(function () {
        render(index + 1);
      }, INTERVAL_MS);
    }

    function go(nextIndex) {
      render(nextIndex);
      startTimer();
    }

    if (prevBtn) {
      prevBtn.addEventListener("click", function () {
        go(index - 1);
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", function () {
        go(index + 1);
      });
    }
    dots.forEach(function (dot, i) {
      dot.addEventListener("click", function () {
        go(i);
      });
    });

    root.addEventListener("keydown", function (e) {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        go(index - 1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        go(index + 1);
      }
    });

    root.addEventListener("mouseenter", function () {
      pausedByHover = true;
      stopTimer();
    });
    root.addEventListener("mouseleave", function () {
      pausedByHover = false;
      startTimer();
    });
    root.addEventListener("focusin", function () {
      pausedByFocus = true;
      stopTimer();
    });
    root.addEventListener("focusout", function (e) {
      if (!root.contains(e.relatedTarget)) {
        pausedByFocus = false;
        startTimer();
      }
    });

    document.addEventListener("visibilitychange", function () {
      if (document.hidden) stopTimer();
      else startTimer();
    });

    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (entries) {
        isVisible = entries.some(function (entry) { return entry.isIntersecting; });
        if (isVisible) startTimer();
        else stopTimer();
      }, { threshold: 0.15 });
      io.observe(root);
    }

    render(0);
    startTimer();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initCarousel);
  } else {
    initCarousel();
  }
})();
